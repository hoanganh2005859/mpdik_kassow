"""Loader and validator for KR810_Frozen630_MPDIK_Dataset_v5.0.0 -- the only dataset V3 accepts.

The dataset is selected by path only (see ``kr810_mpdik.dataset_path_resolver``) and is read in
extracted form only: ``numpy.load(frozen_trials_630.npz, allow_pickle=False)``. There is no zip
reader, no filename fuzzy-match, no directory scan and no seed-based selection.

Every documented invariant is validated before PPO is constructed:

    trial_index             (630,)          int32     == 0 .. 629
    q_initial               (630, 7)        float64
    target_position         (630, 200, 3)   float64
    target_quaternion_wxyz  (630, 200, 4)   float64   wxyz, max |‖q‖ - 1| <= 1e-8

plus: no NaN, no Inf anywhere.

A dataset that fails validation raises ``DatasetError`` with the dataset path, the array name,
the expected and actual shape, the expected and actual dtype, the offending ``trial_index`` and
``waypoint_index`` where they can be determined, and the cause. It is never silently repaired:
this module does not renormalize quaternions, does not resample, does not re-interpolate
waypoints, does not touch ``q_initial`` or ``trial_index``, does not reorder waypoints, and never
synthesizes a target pose or a trajectory.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Union

import numpy as np

from srpdik.exceptions import DatasetError
from srpdik.utils.checksum import sha256_file

from kr810_mpdik.dataset_path_resolver import (
    NPZ_FILENAME,
    ResolvedDatasetPath,
    resolve_dataset_path,
)

NUM_TRIALS = 630
WAYPOINTS_PER_TRIAL = 200
NUM_JOINTS = 7
TOTAL_WAYPOINTS = NUM_TRIALS * WAYPOINTS_PER_TRIAL
QUATERNION_CONVENTION = "wxyz"
MAX_QUATERNION_NORM_ERROR = 1e-8

REQUIRED_ARRAYS = {
    "trial_index": ((NUM_TRIALS,), np.dtype("int32")),
    "q_initial": ((NUM_TRIALS, NUM_JOINTS), np.dtype("float64")),
    "target_position": ((NUM_TRIALS, WAYPOINTS_PER_TRIAL, 3), np.dtype("float64")),
    "target_quaternion_wxyz": ((NUM_TRIALS, WAYPOINTS_PER_TRIAL, 4), np.dtype("float64")),
}


@dataclass(frozen=True)
class DatasetV5:
    """Validated, in-memory Dataset V5 arrays. Never mutated after construction."""

    trial_index: np.ndarray
    q_initial: np.ndarray
    target_position: np.ndarray
    target_quaternion_wxyz: np.ndarray
    npz_path: Path
    dataset_directory: Path
    npz_sha256: str
    path_source: str
    max_quaternion_norm_error: float

    @property
    def source_path(self) -> Path:
        """Backwards-compatible alias for the resolved npz path."""
        return self.npz_path

    @property
    def num_trials(self) -> int:
        return int(self.trial_index.shape[0])

    @property
    def waypoints_per_trial(self) -> int:
        return int(self.target_position.shape[1])

    def as_dict(self) -> dict:
        return {
            "dataset_name": self.dataset_directory.name,
            "dataset_npz_path": str(self.npz_path),
            "dataset_directory": str(self.dataset_directory),
            "dataset_npz_sha256": self.npz_sha256,
            "dataset_path_source": self.path_source,
            "num_trials": self.num_trials,
            "waypoints_per_trial": self.waypoints_per_trial,
            "total_waypoints": self.num_trials * self.waypoints_per_trial,
            "quaternion_convention": QUATERNION_CONVENTION,
            "max_quaternion_norm_error": self.max_quaternion_norm_error,
            "allow_pickle": False,
        }


def _first_bad_index(mask: np.ndarray):
    """(trial_index, waypoint_index) of the first True in ``mask``; waypoint may be None."""
    hits = np.argwhere(mask)
    if hits.size == 0:
        return None, None
    first = hits[0]
    trial = int(first[0]) if first.shape[0] >= 1 else None
    waypoint = int(first[1]) if first.shape[0] >= 2 else None
    return trial, waypoint


def _fail(npz_path: Path, problems: List[str]) -> None:
    raise DatasetError(
        "Dataset V5 validation failed -- refusing to start.\n"
        f"  dataset npz : {npz_path}\n"
        f"  expected    : {NUM_TRIALS} trials x {WAYPOINTS_PER_TRIAL} waypoints "
        f"({TOTAL_WAYPOINTS} waypoints), quaternion convention {QUATERNION_CONVENTION}\n"
        "  problems:\n    - " + "\n    - ".join(problems)
    )


def load_dataset_v5(
    dataset_path: Optional[Union[str, Path, ResolvedDatasetPath]] = None,
) -> DatasetV5:
    """Resolve, load and strictly validate Dataset V5.

    Args:
        dataset_path: ``None`` for the packaged default path, or a dataset directory / npz path
            / an already-resolved :class:`ResolvedDatasetPath`.
    """
    resolved = (
        dataset_path
        if isinstance(dataset_path, ResolvedDatasetPath)
        else resolve_dataset_path(dataset_path)
    )
    npz_path = resolved.npz_path

    if npz_path.name != NPZ_FILENAME:
        raise DatasetError(
            f"Dataset V5 file must be named {NPZ_FILENAME}; got {npz_path.name} ({npz_path})"
        )

    try:
        npz = np.load(npz_path, allow_pickle=False)
    except Exception as exc:  # noqa: BLE001 -- reported with full context, never swallowed
        raise DatasetError(
            "Dataset V5 npz could not be read.\n"
            f"  dataset npz : {npz_path}\n"
            f"  allow_pickle: False\n"
            f"  cause       : {type(exc).__name__}: {exc}"
        ) from exc

    missing = [name for name in REQUIRED_ARRAYS if name not in npz.files]
    if missing:
        _fail(
            npz_path,
            [
                f"array {name!r}: expected shape {REQUIRED_ARRAYS[name][0]}, dtype "
                f"{REQUIRED_ARRAYS[name][1]}; actual: MISSING from the npz "
                f"(present arrays: {sorted(npz.files)}); cause: incomplete or wrong dataset file"
                for name in missing
            ],
        )

    problems: List[str] = []
    arrays = {}
    for name, (expected_shape, expected_dtype) in REQUIRED_ARRAYS.items():
        arr = npz[name]
        arrays[name] = arr
        if arr.shape != expected_shape or arr.dtype != expected_dtype:
            problems.append(
                f"array {name!r}: expected shape {expected_shape}, actual shape {arr.shape}; "
                f"expected dtype {expected_dtype}, actual dtype {arr.dtype}; "
                "cause: the dataset does not match the locked Dataset V5 schema"
            )
    if problems:
        _fail(npz_path, problems)

    # --- finiteness (NaN / Inf), reported with the first offending index ----------------------
    for name, arr in arrays.items():
        bad = ~np.isfinite(arr)
        if bool(np.any(bad)):
            trial, waypoint = _first_bad_index(bad)
            count = int(np.count_nonzero(bad))
            problems.append(
                f"array {name!r}: expected shape {REQUIRED_ARRAYS[name][0]}, actual shape "
                f"{arr.shape}; expected dtype {REQUIRED_ARRAYS[name][1]}, actual dtype "
                f"{arr.dtype}; trial_index {trial}, waypoint_index {waypoint}; "
                f"cause: {count} non-finite value(s) (NaN or Inf)"
            )

    # --- trial_index must be exactly 0 .. 629 -------------------------------------------------
    trial_index = arrays["trial_index"]
    expected_index = np.arange(NUM_TRIALS, dtype=np.int32)
    if not np.array_equal(trial_index, expected_index):
        mismatch = np.argwhere(trial_index != expected_index)
        first = int(mismatch[0][0]) if mismatch.size else None
        actual = int(trial_index[first]) if first is not None else None
        problems.append(
            f"array 'trial_index': expected shape {(NUM_TRIALS,)}, actual shape "
            f"{trial_index.shape}; expected dtype int32, actual dtype {trial_index.dtype}; "
            f"trial_index {first} (expected value {first}, actual value {actual}); "
            "cause: trial_index is not exactly 0..629 in ascending order"
        )

    # --- quaternion convention / norm ---------------------------------------------------------
    quaternions = arrays["target_quaternion_wxyz"]
    norms = np.linalg.norm(quaternions, axis=-1)
    norm_error = np.abs(norms - 1.0)
    max_norm_error = float(np.max(norm_error)) if norm_error.size else 0.0
    if max_norm_error > MAX_QUATERNION_NORM_ERROR:
        trial, waypoint = _first_bad_index(norm_error > MAX_QUATERNION_NORM_ERROR)
        problems.append(
            f"array 'target_quaternion_wxyz': expected shape "
            f"{(NUM_TRIALS, WAYPOINTS_PER_TRIAL, 4)}, actual shape {quaternions.shape}; "
            f"expected dtype float64, actual dtype {quaternions.dtype}; "
            f"trial_index {trial}, waypoint_index {waypoint}; "
            f"cause: max quaternion norm error {max_norm_error:.3e} exceeds "
            f"{MAX_QUATERNION_NORM_ERROR:.0e} (quaternions are used exactly as stored in wxyz "
            "order and are never re-normalized by this package)"
        )

    if problems:
        _fail(npz_path, problems)

    return DatasetV5(
        trial_index=np.array(trial_index, dtype=np.int32, copy=True),
        q_initial=np.array(arrays["q_initial"], dtype=np.float64, copy=True),
        target_position=np.array(arrays["target_position"], dtype=np.float64, copy=True),
        target_quaternion_wxyz=np.array(quaternions, dtype=np.float64, copy=True),
        npz_path=npz_path,
        dataset_directory=resolved.dataset_directory,
        npz_sha256=sha256_file(npz_path),
        path_source=resolved.source,
        max_quaternion_norm_error=max_norm_error,
    )
