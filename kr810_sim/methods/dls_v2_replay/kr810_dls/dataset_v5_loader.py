"""Loader for KR810_Frozen630_MPDIK_Dataset_v5.0.0 -- the only dataset this package accepts.

Supports three input forms for ``path``:

1. The Dataset V5 release ZIP (``KR810_Frozen630_MPDIK_Dataset_v5.0.0.zip``).
2. The already-extracted Dataset V5 directory.
3. A direct path to ``frozen_trials_630.npz``.

Loads with ``numpy.load(..., allow_pickle=False)`` and validates every documented invariant of
the dataset (630 trials, 200 waypoints per trial, exact shapes/dtypes, no NaN/Inf, sequential
trial_index, quaternion norm). Never resamples, rounds, renormalizes, reorders, or renegotiates
the wxyz convention -- a dataset that fails validation raises ``DatasetError``, it is never
silently repaired.
"""

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np

from srpdik.exceptions import DatasetError

NUM_TRIALS = 630
WAYPOINTS_PER_TRIAL = 200
NUM_JOINTS = 7
_NPZ_FILENAME = "frozen_trials_630.npz"
_MAX_QUATERNION_NORM_ERROR = 1e-8

_REQUIRED_ARRAYS = {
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
    source_path: Path


def _locate_npz_in_zip(zf: zipfile.ZipFile) -> str:
    candidates = [n for n in zf.namelist() if Path(n).name == _NPZ_FILENAME]
    if len(candidates) != 1:
        raise DatasetError(
            f"expected exactly one {_NPZ_FILENAME} in the Dataset V5 zip, found {len(candidates)}"
        )
    return candidates[0]


def _locate_npz_in_dir(directory: Path) -> Path:
    direct = directory / _NPZ_FILENAME
    if direct.is_file():
        return direct
    matches = sorted(directory.rglob(_NPZ_FILENAME))
    if len(matches) != 1:
        raise DatasetError(
            f"expected exactly one {_NPZ_FILENAME} under {directory}, found {len(matches)}"
        )
    return matches[0]


def _load_npz(path: Path):
    if not path.exists():
        raise DatasetError(f"Dataset V5 path not found: {path}")

    if path.is_file() and path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            member = _locate_npz_in_zip(zf)
            payload = zf.read(member)
        return np.load(io.BytesIO(payload), allow_pickle=False)

    if path.is_dir():
        return np.load(_locate_npz_in_dir(path), allow_pickle=False)

    if path.is_file() and path.name == _NPZ_FILENAME:
        return np.load(path, allow_pickle=False)

    raise DatasetError(
        f"unrecognized Dataset V5 path (expected a .zip, a directory, or {_NPZ_FILENAME}): {path}"
    )


def load_dataset_v5(path: Union[str, Path]) -> DatasetV5:
    """Load and strictly validate Dataset V5 from a zip, an extracted directory, or the npz file."""
    source_path = Path(path)
    npz = _load_npz(source_path)

    missing = [name for name in _REQUIRED_ARRAYS if name not in npz.files]
    if missing:
        raise DatasetError(f"Dataset V5 npz is missing required array(s): {missing}")

    problems = []
    arrays = {}
    for name, (expected_shape, expected_dtype) in _REQUIRED_ARRAYS.items():
        arr = npz[name]
        if arr.shape != expected_shape:
            problems.append(f"{name}: expected shape {expected_shape}, found {arr.shape}")
        if arr.dtype != expected_dtype:
            problems.append(f"{name}: expected dtype {expected_dtype}, found {arr.dtype}")
        arrays[name] = arr

    if problems:
        raise DatasetError("Dataset V5 shape/dtype validation failed:\n- " + "\n- ".join(problems))

    trial_index = arrays["trial_index"]
    target_quaternion_wxyz = arrays["target_quaternion_wxyz"]

    for name, arr in arrays.items():
        if not np.all(np.isfinite(arr)):
            problems.append(f"{name}: contains NaN or Inf")

    if not np.array_equal(trial_index, np.arange(NUM_TRIALS, dtype=np.int32)):
        problems.append("trial_index is not exactly np.arange(630, dtype=np.int32)")

    quaternion_norms = np.linalg.norm(target_quaternion_wxyz, axis=-1)
    max_norm_error = float(np.max(np.abs(quaternion_norms - 1.0)))
    if max_norm_error > _MAX_QUATERNION_NORM_ERROR:
        problems.append(
            f"target_quaternion_wxyz max norm error {max_norm_error} exceeds "
            f"{_MAX_QUATERNION_NORM_ERROR}"
        )

    if problems:
        raise DatasetError("Dataset V5 validation failed:\n- " + "\n- ".join(problems))

    return DatasetV5(
        trial_index=np.array(trial_index, dtype=np.int32, copy=True),
        q_initial=np.array(arrays["q_initial"], dtype=np.float64, copy=True),
        target_position=np.array(arrays["target_position"], dtype=np.float64, copy=True),
        target_quaternion_wxyz=np.array(target_quaternion_wxyz, dtype=np.float64, copy=True),
        source_path=source_path,
    )
