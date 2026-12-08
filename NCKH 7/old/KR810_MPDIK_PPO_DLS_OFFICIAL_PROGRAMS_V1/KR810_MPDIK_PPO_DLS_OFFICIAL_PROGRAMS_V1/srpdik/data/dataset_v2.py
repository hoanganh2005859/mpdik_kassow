"""Dataset v2 public loader.

Loads exactly what an SR-PPO-DLS episode needs and nothing more:

- per-trial ``q_initial`` plus stable identity (trial_id, trajectory_id, difficulty, content
  hash) from ``trials/{split}.npz``;
- per-trajectory target poses (position + wxyz quaternion) from
  ``trajectories/{split}/{trajectory_id}.npz``.

Hard guarantees:

- every ``np.load`` uses ``allow_pickle=False``;
- any protected field name appearing in a loaded archive is a fatal error, not a field that is
  quietly dropped -- if a protected export is opened by mistake, the run stops;
- ``frozen_test`` is refused by the split guard before a path is ever built;
- trajectories, trials and waypoints are addressed by stable string/int IDs, never by
  positional index into a directory listing.
"""

import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from srpdik.constants import (
    FORBIDDEN_FIELD_SUBSTRINGS,
    TRIAL_DIFFICULTIES,
    WAYPOINTS_PER_TRAJECTORY,
)
from srpdik.data.discovery import validate_dataset_root
from srpdik.data.split_guard import assert_split_access_allowed
from srpdik.exceptions import DatasetError
from srpdik.kinematics.quaternion_utils import quaternion_wxyz_to_matrix
from srpdik.utils.checksum import sha256_file

#: Keys the loader reads from a trials archive. Anything else present is ignored unless it is
#: a protected field name, which is fatal.
_TRIAL_KEYS = (
    "trial_id",
    "trajectory_id",
    "trajectory_family",
    "difficulty",
    "difficulty_id",
    "q_initial",
    "first_target_position",
    "first_target_quaternion_wxyz",
    "content_hash",
)

_TRAJECTORY_KEYS = ("waypoint_id", "target_position", "target_quaternion")


@dataclass(frozen=True)
class TrialRecord:
    """One trial: a trajectory plus the difficulty-specific true initial configuration."""

    trial_id: str
    trajectory_id: str
    trajectory_family: str
    difficulty: str
    difficulty_id: int
    q_initial: np.ndarray
    content_hash: str
    split: str


@dataclass(frozen=True)
class TrajectoryTargets:
    """Per-waypoint target poses for one trajectory. Contains no joint-space reference."""

    trajectory_id: str
    split: str
    waypoint_ids: np.ndarray  # (N,) int
    target_positions: np.ndarray  # (N, 3) float64, meters
    target_quaternions_wxyz: np.ndarray  # (N, 4) float64, unit, wxyz
    content_hash: str

    @property
    def num_waypoints(self) -> int:
        return int(self.target_positions.shape[0])

    def rotation_matrix(self, waypoint_index: int) -> np.ndarray:
        """Target rotation matrix at a waypoint index, built from the stored wxyz quaternion."""
        return quaternion_wxyz_to_matrix(self.target_quaternions_wxyz[waypoint_index])

    def target(self, waypoint_index: int) -> Tuple[np.ndarray, np.ndarray]:
        """``(position, rotation_matrix)`` at a waypoint index."""
        if not 0 <= waypoint_index < self.num_waypoints:
            raise DatasetError(
                f"waypoint index {waypoint_index} out of range for trajectory "
                f"{self.trajectory_id} (0..{self.num_waypoints - 1})"
            )
        return (
            self.target_positions[waypoint_index].copy(),
            self.rotation_matrix(waypoint_index),
        )


def _assert_no_protected_fields(keys: Sequence[str], source: Path) -> None:
    offending = sorted(
        {
            key
            for key in keys
            for marker in FORBIDDEN_FIELD_SUBSTRINGS
            if marker in str(key).lower()
        }
    )
    if offending:
        raise DatasetError(
            f"archive {source} exposes protected field(s) {offending}; this project must only "
            "read a public export. Refusing to continue."
        )


def _load_npz(path: Path) -> Dict[str, np.ndarray]:
    """Load an .npz with pickling disabled, rejecting protected field names."""
    if not path.is_file():
        raise DatasetError(f"required dataset file not found: {path}")
    with np.load(path, allow_pickle=False) as archive:
        _assert_no_protected_fields(archive.files, path)
        return {key: np.array(archive[key], copy=True) for key in archive.files}


class DatasetV2:
    """Read-only accessor for one Dataset v2 root.

    The split is fixed at construction and screened by the split guard, so no later call can
    widen access. ``training_mode=True`` (the default) restricts the instance to
    ``development``.
    """

    def __init__(
        self,
        dataset_root: Path,
        split: str = "development",
        *,
        training_mode: bool = True,
        validation_authorized: bool = False,
        verify_root: bool = True,
    ) -> None:
        root = Path(dataset_root)
        # Screen the split BEFORE building any path into the dataset.
        self.split = assert_split_access_allowed(
            split,
            path=root,
            training_mode=training_mode,
            validation_authorized=validation_authorized,
        )
        if verify_root:
            candidate = validate_dataset_root(root, strict=True)
            self.root = candidate.root
            self.version = candidate.version
        else:
            self.root = root.resolve()
            self.version = (self.root / "VERSION").read_text(encoding="utf-8").strip()

        self.training_mode = training_mode
        self._trials: Optional[List[TrialRecord]] = None
        self._trials_by_id: Dict[str, TrialRecord] = {}
        self._trajectory_cache: Dict[str, TrajectoryTargets] = {}
        self._trajectory_hashes: Optional[Dict[str, str]] = None

    # ---- identity -----------------------------------------------------------------

    @property
    def trials_path(self) -> Path:
        return self.root / "trials" / f"{self.split}.npz"

    @property
    def trajectory_dir(self) -> Path:
        return self.root / "trajectories" / self.split

    @lru_cache(maxsize=1)
    def manifest_fingerprint(self) -> str:
        """Stable fingerprint of the dataset identity, used in every baseline-cache key.

        Hashes the DATASET_MANIFEST.json bytes rather than a derived summary, so any change to
        the declared counts, splits or revisions invalidates cached baselines.
        """
        return sha256_file(self.root / "DATASET_MANIFEST.json")

    # ---- trials -------------------------------------------------------------------

    def _load_trials(self) -> List[TrialRecord]:
        if self._trials is not None:
            return self._trials

        raw = _load_npz(self.trials_path)
        missing = [key for key in _TRIAL_KEYS if key not in raw]
        if missing:
            raise DatasetError(f"{self.trials_path} is missing required key(s): {missing}")

        q_initial = np.asarray(raw["q_initial"], dtype=np.float64)
        if q_initial.ndim != 2 or q_initial.shape[1] != 7:
            raise DatasetError(
                f"{self.trials_path}: q_initial must have shape (n_trials, 7), got "
                f"{q_initial.shape}"
            )
        if not np.all(np.isfinite(q_initial)):
            raise DatasetError(f"{self.trials_path}: q_initial contains non-finite values")

        records = []
        for i in range(q_initial.shape[0]):
            difficulty = str(raw["difficulty"][i])
            if difficulty not in TRIAL_DIFFICULTIES:
                raise DatasetError(
                    f"{self.trials_path}: unexpected difficulty {difficulty!r} at row {i}; "
                    f"expected one of {TRIAL_DIFFICULTIES}"
                )
            records.append(
                TrialRecord(
                    trial_id=str(raw["trial_id"][i]),
                    trajectory_id=str(raw["trajectory_id"][i]),
                    trajectory_family=str(raw["trajectory_family"][i]),
                    difficulty=difficulty,
                    difficulty_id=int(raw["difficulty_id"][i]),
                    q_initial=q_initial[i].copy(),
                    content_hash=str(raw["content_hash"][i]),
                    split=self.split,
                )
            )

        trial_ids = [record.trial_id for record in records]
        if len(set(trial_ids)) != len(trial_ids):
            raise DatasetError(f"{self.trials_path}: duplicate trial_id values")

        self._trials = records
        self._trials_by_id = {record.trial_id: record for record in records}
        return records

    def trials(self) -> List[TrialRecord]:
        """All trials in this split, in stable file order."""
        return list(self._load_trials())

    def trial_ids(self) -> List[str]:
        return [record.trial_id for record in self._load_trials()]

    def trial(self, trial_id: str) -> TrialRecord:
        """One trial by its stable ID."""
        self._load_trials()
        if trial_id not in self._trials_by_id:
            raise DatasetError(f"unknown trial_id {trial_id!r} in split {self.split!r}")
        return self._trials_by_id[trial_id]

    def trials_by_difficulty(self, difficulty: str) -> List[TrialRecord]:
        if difficulty not in TRIAL_DIFFICULTIES:
            raise DatasetError(
                f"unknown difficulty {difficulty!r}; expected one of {TRIAL_DIFFICULTIES}"
            )
        return [record for record in self._load_trials() if record.difficulty == difficulty]

    # ---- trajectories --------------------------------------------------------------

    def _manifest_hashes(self) -> Dict[str, str]:
        """``{trajectory_id: content_hash}`` from the public trajectory manifest."""
        if self._trajectory_hashes is not None:
            return self._trajectory_hashes
        manifest_path = self.root / "trajectories" / "public_trajectory_manifest.csv"
        if not manifest_path.is_file():
            raise DatasetError(f"public trajectory manifest not found: {manifest_path}")
        hashes: Dict[str, str] = {}
        with open(manifest_path, "r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("split") == self.split:
                    hashes[row["trajectory_id"]] = row["content_hash"]
        if not hashes:
            raise DatasetError(
                f"{manifest_path} lists no trajectories for split {self.split!r}"
            )
        self._trajectory_hashes = hashes
        return hashes

    def trajectory_ids(self) -> List[str]:
        """Trajectory IDs in this split, from the manifest (not a directory listing)."""
        return sorted(self._manifest_hashes())

    def trajectory(self, trajectory_id: str) -> TrajectoryTargets:
        """Target poses for one trajectory, by stable ID. Cached per instance."""
        if trajectory_id in self._trajectory_cache:
            return self._trajectory_cache[trajectory_id]

        hashes = self._manifest_hashes()
        if trajectory_id not in hashes:
            raise DatasetError(
                f"trajectory {trajectory_id!r} is not listed for split {self.split!r}"
            )

        path = self.trajectory_dir / f"{trajectory_id}.npz"
        raw = _load_npz(path)
        missing = [key for key in _TRAJECTORY_KEYS if key not in raw]
        if missing:
            raise DatasetError(f"{path} is missing required key(s): {missing}")

        positions = np.asarray(raw["target_position"], dtype=np.float64)
        quaternions = np.asarray(raw["target_quaternion"], dtype=np.float64)
        waypoint_ids = np.asarray(raw["waypoint_id"]).astype(np.int64)

        if positions.shape != (WAYPOINTS_PER_TRAJECTORY, 3):
            raise DatasetError(
                f"{path}: target_position must have shape "
                f"({WAYPOINTS_PER_TRAJECTORY}, 3), got {positions.shape}"
            )
        if quaternions.shape != (WAYPOINTS_PER_TRAJECTORY, 4):
            raise DatasetError(
                f"{path}: target_quaternion must have shape "
                f"({WAYPOINTS_PER_TRAJECTORY}, 4), got {quaternions.shape}"
            )
        if waypoint_ids.shape != (WAYPOINTS_PER_TRAJECTORY,):
            raise DatasetError(
                f"{path}: waypoint_id must have shape ({WAYPOINTS_PER_TRAJECTORY},), got "
                f"{waypoint_ids.shape}"
            )
        if not (np.all(np.isfinite(positions)) and np.all(np.isfinite(quaternions))):
            raise DatasetError(f"{path}: target pose arrays contain non-finite values")

        norms = np.linalg.norm(quaternions, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-6):
            raise DatasetError(
                f"{path}: target quaternions are not unit norm "
                f"(min={norms.min():.6f}, max={norms.max():.6f})"
            )
        if not np.array_equal(waypoint_ids, np.arange(WAYPOINTS_PER_TRAJECTORY)):
            raise DatasetError(f"{path}: waypoint_id must be 0..{WAYPOINTS_PER_TRAJECTORY - 1}")

        targets = TrajectoryTargets(
            trajectory_id=trajectory_id,
            split=self.split,
            waypoint_ids=waypoint_ids,
            target_positions=positions,
            target_quaternions_wxyz=quaternions,
            content_hash=hashes[trajectory_id],
        )
        self._trajectory_cache[trajectory_id] = targets
        return targets

    def targets_for_trial(self, trial_id: str) -> TrajectoryTargets:
        """Target poses for the trajectory a trial belongs to."""
        return self.trajectory(self.trial(trial_id).trajectory_id)

    # ---- summary --------------------------------------------------------------------

    def summary(self) -> dict:
        """Counts and identity for logging/preflight. Contains no per-sample data."""
        trials = self._load_trials()
        return {
            "root": str(self.root),
            "split": self.split,
            "version": self.version,
            "manifest_fingerprint": self.manifest_fingerprint(),
            "num_trials": len(trials),
            "num_trajectories": len(self.trajectory_ids()),
            "waypoints_per_trajectory": WAYPOINTS_PER_TRAJECTORY,
            "difficulties": sorted({record.difficulty for record in trials}),
            "training_mode": self.training_mode,
        }
