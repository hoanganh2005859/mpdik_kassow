"""Lazy loading of benchmark targets and recorded method results.

Nothing is read at import time. Each 81 MB per-waypoint CSV is read at most once, to build a
small NPZ cache of the recorded columns; afterwards only the cache is touched.

Both methods are read the same way: recorded joint vectors from a joint-solutions NPZ, recorded
errors from the run's own waypoint CSV. Nothing is recomputed, and a method whose results are
absent reports itself unavailable rather than falling back to the other one.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .. import config


@dataclass(frozen=True)
class TrialData:
    """Everything the replay engine needs for one trial of one method."""

    trial_index: int
    method: str
    q_initial: np.ndarray            # (7,)
    target_position: np.ndarray      # (200, 3)
    target_quaternion: np.ndarray    # (200, 4) wxyz
    q_recorded: np.ndarray | None    # (200, 7) — None when the method has no results
    q_valid: np.ndarray | None       # (200,) bool
    waypoint_success: np.ndarray | None
    waypoint_source: np.ndarray | None
    attempts_used: np.ndarray | None
    position_error_mm: np.ndarray | None
    orientation_error_deg: np.ndarray | None
    # What `attempts_used` counts for this method: PPO rescue attempts for MPDIK, solver
    # iterations for DLS. The two are not comparable and are never labelled the same.
    attempts_label: str = "attempts"

    @property
    def available(self) -> bool:
        return self.q_recorded is not None


class Benchmark:
    """The 630x200 target set. Small enough (about 10 MB) to hold once in memory."""

    @cached_property
    def _arrays(self) -> dict[str, np.ndarray]:
        with np.load(config.BENCHMARK_NPZ, allow_pickle=False) as data:
            arrays = {k: data[k] for k in data.files}
        if arrays["target_position"].shape != (
            config.N_TRIALS, config.WAYPOINTS_PER_TRIAL, 3
        ):
            raise RuntimeError(f"unexpected target_position shape {arrays['target_position'].shape}")
        return arrays

    def q_initial(self, trial_index: int) -> np.ndarray:
        return self._arrays["q_initial"][trial_index]

    def target_position(self, trial_index: int) -> np.ndarray:
        return self._arrays["target_position"][trial_index]

    def target_quaternion(self, trial_index: int) -> np.ndarray:
        return self._arrays["target_quaternion_wxyz"][trial_index]

    @property
    def all_target_positions(self) -> np.ndarray:
        return self._arrays["target_position"]


def _build_error_cache(
    waypoint_csv, cache_path, columns: dict[str, str], verbose: bool = True
) -> None:
    """One pass over a 126 000-row waypoint CSV -> a small NPZ of the recorded columns.

    `columns` maps cache array name -> CSV column name. Reads only; the CSV is never modified.
    """
    shape = (config.N_TRIALS, config.WAYPOINTS_PER_TRIAL)
    # float64, not float32: the readout prints six decimals, and float32 only carries about seven
    # significant digits, so a 73.0404695753043 mm error would be shown as 73.040466 mm. The cache
    # must reproduce the recorded value exactly, and 4 MB instead of 2 MB costs nothing.
    arrays = {name: np.full(shape, np.nan, dtype=np.float64) for name in columns}
    if verbose:
        print(f"building error cache from {waypoint_csv.name} (one-time) ...")

    rows = 0
    with waypoint_csv.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            t = int(row["trial_index"])
            k = int(row["waypoint_index"])
            for name, column in columns.items():
                value = row[column]
                arrays[name][t, k] = float(value) if value not in ("", "None") else np.nan
            rows += 1

    expected_rows = config.N_TRIALS * config.WAYPOINTS_PER_TRIAL
    if rows != expected_rows:
        raise RuntimeError(f"expected {expected_rows} waypoint rows, read {rows}")

    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **arrays)
    if verbose:
        size_kb = cache_path.stat().st_size / 1024
        print(f"  wrote {cache_path.name} ({size_kb:.0f} KB) from {rows} rows")


class MpdikResults:
    """The recorded MPDIK V7 joint solutions and per-waypoint errors."""

    available = True

    @cached_property
    def _solutions(self) -> dict[str, np.ndarray]:
        with np.load(config.MPDIK_JOINTS_NPZ, allow_pickle=False) as data:
            arrays = {k: data[k] for k in data.files}
        expected = (config.N_TRIALS, config.WAYPOINTS_PER_TRIAL, config.N_JOINTS)
        if arrays["q_solution"].shape != expected:
            raise RuntimeError(f"unexpected q_solution shape {arrays['q_solution'].shape}")
        return arrays

    @cached_property
    def _errors(self) -> dict[str, np.ndarray]:
        if not config.MPDIK_ERROR_CACHE.exists():
            build_mpdik_error_cache()
        with np.load(config.MPDIK_ERROR_CACHE, allow_pickle=False) as data:
            return {k: data[k] for k in data.files}

    @property
    def waypoint_success(self) -> np.ndarray:
        """(630, 200) bool, exactly as the run recorded it."""
        return self._solutions["waypoint_success"]

    def trial(self, trial_index: int) -> dict[str, np.ndarray]:
        solutions, errors = self._solutions, self._errors
        return {
            "q_recorded": solutions["q_solution"][trial_index],
            "waypoint_success": solutions["waypoint_success"][trial_index],
            "waypoint_source": solutions["waypoint_source"][trial_index],
            "attempts_used": solutions["attempts_used"][trial_index],
            "position_error_mm": errors["position_error_mm"][trial_index],
            "orientation_error_deg": errors["orientation_error_deg"][trial_index],
            "baseline_position_error_mm": errors["baseline_position_error_mm"][trial_index],
            "baseline_orientation_error_deg": errors["baseline_orientation_error_deg"][trial_index],
        }


def build_mpdik_error_cache(verbose: bool = True) -> None:
    _build_error_cache(
        config.MPDIK_WAYPOINT_CSV,
        config.MPDIK_ERROR_CACHE,
        {
            "position_error_mm": "position_error_mm",
            "orientation_error_deg": "orientation_error_deg",
            "baseline_position_error_mm": "baseline_position_error_mm",
            "baseline_orientation_error_deg": "baseline_orientation_error_deg",
        },
        verbose,
    )


class DlsResults:
    """The reproduced pure-DLS joint solutions and per-waypoint errors.

    `available` is False until the run exists on disk, which keeps the app usable — and honest —
    before `methods/dls_v2_replay/run_dls_630.py` has been run.
    """

    @property
    def available(self) -> bool:
        return config.DLS_JOINTS_NPZ.exists() and config.DLS_WAYPOINT_CSV.exists()

    @cached_property
    def _solutions(self) -> dict[str, np.ndarray]:
        with np.load(config.DLS_JOINTS_NPZ, allow_pickle=False) as data:
            arrays = {k: data[k] for k in data.files}
        expected = (config.N_TRIALS, config.WAYPOINTS_PER_TRIAL, config.N_JOINTS)
        if arrays["q_solution"].shape != expected:
            raise RuntimeError(f"unexpected q_solution shape {arrays['q_solution'].shape}")
        covered = arrays["trial_index"]
        if not np.array_equal(covered, np.arange(config.N_TRIALS)):
            raise RuntimeError("the DLS run does not cover trials 0..629 in order")
        return arrays

    @cached_property
    def _errors(self) -> dict[str, np.ndarray]:
        if not config.DLS_ERROR_CACHE.exists():
            build_dls_error_cache()
        with np.load(config.DLS_ERROR_CACHE, allow_pickle=False) as data:
            return {k: data[k] for k in data.files}

    @cached_property
    def _failure_reason(self) -> np.ndarray:
        """(630, 200) of the recorded `failure_reason`, '' where the waypoint converged."""
        reasons = np.empty((config.N_TRIALS, config.WAYPOINTS_PER_TRIAL), dtype=object)
        reasons[:] = ""
        with config.DLS_WAYPOINT_CSV.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                reasons[int(row["trial_index"]), int(row["waypoint_index"])] = row["failure_reason"]
        return reasons

    @property
    def waypoint_success(self) -> np.ndarray:
        """(630, 200) bool, exactly as the run recorded it."""
        return self._solutions["waypoint_success"]

    def trial(self, trial_index: int) -> dict[str, np.ndarray]:
        solutions, errors = self._solutions, self._errors
        reasons = self._failure_reason[trial_index]
        success = solutions["waypoint_success"][trial_index]
        source = np.array(
            [r if r else ("dls_converged" if ok else "dls_below_standard")
             for r, ok in zip(reasons, success)],
            dtype=object,
        )
        return {
            "q_recorded": solutions["q_solution"][trial_index],
            "waypoint_success": success,
            "waypoint_source": source,
            "attempts_used": errors["iterations"][trial_index],
            "position_error_mm": errors["position_error_mm"][trial_index],
            "orientation_error_deg": errors["orientation_error_deg"][trial_index],
        }


def build_dls_error_cache(verbose: bool = True) -> None:
    _build_error_cache(
        config.DLS_WAYPOINT_CSV,
        config.DLS_ERROR_CACHE,
        {
            "position_error_mm": "position_error_mm",
            "orientation_error_deg": "orientation_error_deg",
            "iterations": "iterations",
        },
        verbose,
    )


class TrialLoader:
    """Front door for the replay engine: `load(trial_index, method)`."""

    def __init__(self) -> None:
        self.benchmark = Benchmark()
        self.mpdik = MpdikResults()
        self.dls = DlsResults()

    def _unavailable(self, common: dict) -> TrialData:
        return TrialData(
            **common,
            q_recorded=None, q_valid=None, waypoint_success=None, waypoint_source=None,
            attempts_used=None, position_error_mm=None, orientation_error_deg=None,
        )

    def load(self, trial_index: int, method: str) -> TrialData:
        common = {
            "trial_index": trial_index,
            "method": method,
            "q_initial": self.benchmark.q_initial(trial_index),
            "target_position": self.benchmark.target_position(trial_index),
            "target_quaternion": self.benchmark.target_quaternion(trial_index),
        }
        if method == "mpdik":
            source, label = self.mpdik, "PPO attempts"
        elif method == "dls":
            source, label = self.dls, "iterations"
        else:
            raise ValueError(f"unknown method {method!r}")

        if not source.available:
            return self._unavailable(common)

        payload = source.trial(trial_index)
        q = payload["q_recorded"]
        return TrialData(
            **common,
            q_recorded=q,
            q_valid=np.isfinite(q).all(axis=1),
            waypoint_success=payload["waypoint_success"],
            waypoint_source=payload["waypoint_source"],
            attempts_used=payload["attempts_used"],
            position_error_mm=payload["position_error_mm"],
            orientation_error_deg=payload["orientation_error_deg"],
            attempts_label=label,
        )
