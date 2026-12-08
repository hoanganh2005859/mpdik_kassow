"""Loader for the Dataset v2 ``tier1_point_ik/{split}.npz`` public export.

MPDIK's primary training mode (prompt section 9.1) is Point-IK: one target pose per episode,
reset at the sample's ``q_initial``. This loader reads exactly the public fields listed in
``metadata/DATASET_SCHEMA.json`` -- ``sample_id``, ``q_initial``, ``target_position``,
``target_quaternion_wxyz``, and public difficulty metadata -- and nothing else. There is no
q-target-reference field in this file to accidentally read; the forbidden-substring check below
is still applied as defense in depth, matching ``srpdik.data.dataset_v2``'s policy.

Reuses (does not duplicate) ``srpdik.data.split_guard`` and ``srpdik.data.discovery`` -- the
fail-closed split policy and dataset-root validation are exactly the same policy the SR-PPO
trajectory loader uses, since a dataset root is a dataset root regardless of which method reads
it.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from srpdik.data.discovery import validate_dataset_root
from srpdik.data.split_guard import assert_split_access_allowed
from srpdik.exceptions import DatasetError
from srpdik.mpdik_constants import FORBIDDEN_FIELD_SUBSTRINGS
from srpdik.utils.checksum import sha256_file

_REQUIRED_KEYS = (
    "sample_id",
    "q_initial",
    "target_position",
    "target_quaternion_wxyz",
    "difficulty_id",
    "content_hash",
)


@dataclass(frozen=True)
class PointIKSample:
    """One Point-IK sample: a starting joint configuration and a single target pose."""

    sample_id: str
    split: str
    difficulty_id: int
    q_initial: np.ndarray  # (7,) float64, radians
    target_position: np.ndarray  # (3,) float64, meters
    target_quaternion_wxyz: np.ndarray  # (4,) float64, unit norm
    content_hash: str
    #: Public difficulty metadata -- reporting only, never fed to observation/action/reward.
    position_distance_m: Optional[float] = None
    orientation_distance_rad: Optional[float] = None


def _assert_no_protected_fields(keys, source: Path) -> None:
    offending = sorted(
        {key for key in keys for marker in FORBIDDEN_FIELD_SUBSTRINGS if marker in str(key).lower()}
    )
    if offending:
        raise DatasetError(
            f"archive {source} exposes protected field(s) {offending}; refusing to continue."
        )


class PointIKDatasetV2:
    """Read-only accessor for one split of the Dataset v2 Point-IK public export."""

    def __init__(
        self,
        dataset_root,
        split: str = "development",
        *,
        training_mode: bool = True,
        validation_authorized: bool = False,
    ) -> None:
        root = Path(dataset_root)
        self.split = assert_split_access_allowed(
            split, path=root, training_mode=training_mode, validation_authorized=validation_authorized
        )
        candidate = validate_dataset_root(root, strict=True)
        self.root = candidate.root
        self.version = candidate.version
        self.training_mode = training_mode
        self._samples: Optional[List[PointIKSample]] = None
        self._samples_by_id: Dict[str, PointIKSample] = {}

    @property
    def samples_path(self) -> Path:
        return self.root / "tier1_point_ik" / f"{self.split}.npz"

    @lru_cache(maxsize=1)
    def manifest_fingerprint(self) -> str:
        return sha256_file(self.root / "DATASET_MANIFEST.json")

    def _load(self) -> List[PointIKSample]:
        if self._samples is not None:
            return self._samples

        path = self.samples_path
        if not path.is_file():
            raise DatasetError(f"required dataset file not found: {path}")
        with np.load(path, allow_pickle=False) as archive:
            _assert_no_protected_fields(archive.files, path)
            raw = {key: np.array(archive[key], copy=True) for key in archive.files}

        missing = [key for key in _REQUIRED_KEYS if key not in raw]
        if missing:
            raise DatasetError(f"{path} is missing required key(s): {missing}")

        q_initial = np.asarray(raw["q_initial"], dtype=np.float64)
        target_position = np.asarray(raw["target_position"], dtype=np.float64)
        target_quaternion = np.asarray(raw["target_quaternion_wxyz"], dtype=np.float64)
        if q_initial.ndim != 2 or q_initial.shape[1] != 7:
            raise DatasetError(f"{path}: q_initial must have shape (N, 7), got {q_initial.shape}")
        n = q_initial.shape[0]
        if target_position.shape != (n, 3):
            raise DatasetError(f"{path}: target_position must have shape ({n}, 3)")
        if target_quaternion.shape != (n, 4):
            raise DatasetError(f"{path}: target_quaternion_wxyz must have shape ({n}, 4)")
        if not (np.all(np.isfinite(q_initial)) and np.all(np.isfinite(target_position))
                and np.all(np.isfinite(target_quaternion))):
            raise DatasetError(f"{path}: sample arrays contain non-finite values")

        norms = np.linalg.norm(target_quaternion, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-6):
            raise DatasetError(f"{path}: target_quaternion_wxyz is not unit norm")

        position_distance = raw.get("position_distance_m")
        orientation_distance = raw.get("orientation_distance_rad")

        records = []
        sample_ids = raw["sample_id"]
        for i in range(n):
            records.append(
                PointIKSample(
                    sample_id=str(sample_ids[i]),
                    split=self.split,
                    difficulty_id=int(raw["difficulty_id"][i]),
                    q_initial=q_initial[i].copy(),
                    target_position=target_position[i].copy(),
                    target_quaternion_wxyz=target_quaternion[i].copy(),
                    content_hash=str(raw["content_hash"][i]),
                    position_distance_m=(
                        float(position_distance[i]) if position_distance is not None else None
                    ),
                    orientation_distance_rad=(
                        float(orientation_distance[i]) if orientation_distance is not None else None
                    ),
                )
            )

        ids = [record.sample_id for record in records]
        if len(set(ids)) != len(ids):
            raise DatasetError(f"{path}: duplicate sample_id values")

        self._samples = records
        self._samples_by_id = {record.sample_id: record for record in records}
        return records

    def samples(self) -> List[PointIKSample]:
        return list(self._load())

    def sample_ids(self) -> List[str]:
        return [record.sample_id for record in self._load()]

    def sample(self, sample_id: str) -> PointIKSample:
        self._load()
        if sample_id not in self._samples_by_id:
            raise DatasetError(f"unknown Point-IK sample_id {sample_id!r} in split {self.split!r}")
        return self._samples_by_id[sample_id]

    def summary(self) -> dict:
        samples = self._load()
        return {
            "root": str(self.root),
            "split": self.split,
            "version": self.version,
            "manifest_fingerprint": self.manifest_fingerprint(),
            "num_samples": len(samples),
            "training_mode": self.training_mode,
        }
