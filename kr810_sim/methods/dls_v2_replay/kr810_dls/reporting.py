"""CSV/JSON reporting for a kr810_dls_v2 benchmark run.

All aggregation here follows the single "standard" success definition (0.0001 m / 0.1 deg) and
is computed directly from the per-waypoint errors -- overall RMSE is computed over every waypoint
error at once, never as the arithmetic mean of 630 per-trial RMSE values (those measure different
things and must not be conflated).
"""

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Optional

from kr810_dls.evaluator import TrialResult, WaypointRecord

WAYPOINTS_PER_TRIAL = 200

TRIAL_CSV_FIELDS = [
    "trial_index",
    "successful_waypoints",
    "failed_waypoints",
    "waypoint_success_percentage",
    "complete_trajectory_success",
    "first_failed_waypoint",
    "position_rmse_mm_all_200",
    "orientation_rmse_deg_all_200",
    "mean_position_error_mm",
    "mean_orientation_error_deg",
    "maximum_position_error_mm",
    "maximum_orientation_error_deg",
    "total_iterations",
    "mean_iterations",
    "maximum_iterations",
    "total_solve_time_ms",
    "mean_solve_time_ms",
    "stagnation_count",
    "max_iterations_count",
    "joint_limit_failure_count",
    "fatal_failure_count",
]

WAYPOINT_CSV_FIELDS = [
    "trial_index",
    "waypoint_index",
    "position_error_m",
    "position_error_mm",
    "orientation_error_rad",
    "orientation_error_deg",
    "standard_success",
    "solver_success",
    "iterations",
    "solve_time_ms",
    "sigma_min",
    "damping",
    "failure_reason",
    # REPLAY ADDITION: the joint vector the solver returned for this waypoint. Empty when the
    # waypoint was unattempted or non-finite -- never a fabricated zero.
    "q1",
    "q2",
    "q3",
    "q4",
    "q5",
    "q6",
    "q7",
]

JOINT_SOLUTIONS_NPZ_STEM = "trajectory_joint_solutions"
N_JOINTS = 7

FAILURE_SUMMARY_CSV_FIELDS = ["failure_reason", "waypoint_count"]


def _rms(values) -> float:
    values = list(values)
    if not values:
        return float("nan")
    return math.sqrt(sum(v * v for v in values) / len(values))


def _mean(values) -> float:
    values = list(values)
    if not values:
        return float("nan")
    return sum(values) / len(values)


def waypoint_row(record: WaypointRecord) -> dict:
    return {
        "trial_index": record.trial_index,
        "waypoint_index": record.waypoint_index,
        "position_error_m": record.position_error_m,
        "position_error_mm": record.position_error_mm,
        "orientation_error_rad": record.orientation_error_rad,
        "orientation_error_deg": record.orientation_error_deg,
        "standard_success": record.standard_success,
        "solver_success": record.solver_success,
        "iterations": record.iterations,
        "solve_time_ms": record.solve_time_ms,
        "sigma_min": record.sigma_min,
        "damping": record.damping,
        "failure_reason": record.failure_reason or "",
        **{
            f"q{j + 1}": (
                "" if record.q_solution is None else repr(float(record.q_solution[j]))
            )
            for j in range(N_JOINTS)
        },
    }


def trial_row(trial: TrialResult) -> dict:
    waypoints = trial.waypoints
    n = len(waypoints)
    position_errors_mm = [w.position_error_mm for w in waypoints]
    orientation_errors_deg = [w.orientation_error_deg for w in waypoints]
    iterations = [w.iterations for w in waypoints]
    solve_times_ms = [w.solve_time_ms for w in waypoints]

    return {
        "trial_index": trial.trial_index,
        "successful_waypoints": trial.successful_waypoints,
        "failed_waypoints": trial.failed_waypoints,
        "waypoint_success_percentage": (trial.successful_waypoints / n * 100.0) if n else 0.0,
        "complete_trajectory_success": trial.complete_trajectory_success,
        "first_failed_waypoint": trial.first_failed_waypoint,
        "position_rmse_mm_all_200": _rms(position_errors_mm),
        "orientation_rmse_deg_all_200": _rms(orientation_errors_deg),
        "mean_position_error_mm": _mean(position_errors_mm),
        "mean_orientation_error_deg": _mean(orientation_errors_deg),
        "maximum_position_error_mm": max(position_errors_mm) if position_errors_mm else float("nan"),
        "maximum_orientation_error_deg": (
            max(orientation_errors_deg) if orientation_errors_deg else float("nan")
        ),
        "total_iterations": sum(iterations),
        "mean_iterations": _mean(iterations),
        "maximum_iterations": max(iterations) if iterations else 0,
        "total_solve_time_ms": sum(solve_times_ms),
        "mean_solve_time_ms": _mean(solve_times_ms),
        "stagnation_count": sum(1 for w in waypoints if w.failure_reason == "stagnation"),
        "max_iterations_count": sum(1 for w in waypoints if w.failure_reason == "max_iterations"),
        "joint_limit_failure_count": sum(
            1 for w in waypoints if w.failure_reason == "joint_limit_failure"
        ),
        "fatal_failure_count": sum(1 for w in waypoints if w.fatal),
    }


def overall_summary(
    trial_results: List[TrialResult],
    total_runtime_seconds: float,
    position_threshold_mm: float,
    orientation_threshold_deg: float,
) -> dict:
    all_waypoints = [w for trial in trial_results for w in trial.waypoints]
    evaluated_trials = len(trial_results)
    evaluated_waypoints = len(all_waypoints)

    successful_waypoints = sum(1 for w in all_waypoints if w.standard_success)
    failed_waypoints = evaluated_waypoints - successful_waypoints
    complete_trajectory_runs = sum(1 for t in trial_results if t.complete_trajectory_success)
    failed_trajectory_runs = evaluated_trials - complete_trajectory_runs
    successful_waypoints_per_trial = [t.successful_waypoints for t in trial_results]

    position_errors_mm_all = [w.position_error_mm for w in all_waypoints]
    orientation_errors_deg_all = [w.orientation_error_deg for w in all_waypoints]

    non_finite_result_count = sum(
        1
        for w in all_waypoints
        if w.fatal or not (math.isfinite(w.position_error_m) and math.isfinite(w.orientation_error_deg))
    )

    return {
        "evaluated_trials": evaluated_trials,
        "waypoints_per_trial": WAYPOINTS_PER_TRIAL,
        "evaluated_waypoints": evaluated_waypoints,
        "standard_position_threshold_mm": position_threshold_mm,
        "standard_orientation_threshold_deg": orientation_threshold_deg,
        "successful_waypoints": successful_waypoints,
        "failed_waypoints": failed_waypoints,
        "successful_waypoint_percentage": (
            successful_waypoints / evaluated_waypoints * 100.0 if evaluated_waypoints else 0.0
        ),
        "complete_trajectory_runs": complete_trajectory_runs,
        "failed_trajectory_runs": failed_trajectory_runs,
        "trajectory_completion_percentage": (
            complete_trajectory_runs / evaluated_trials * 100.0 if evaluated_trials else 0.0
        ),
        "mean_successful_waypoints_per_trial": _mean(successful_waypoints_per_trial),
        "overall_position_rmse_mm_all_126000": _rms(position_errors_mm_all),
        "overall_orientation_rmse_deg_all_126000": _rms(orientation_errors_deg_all),
        "total_iterations": sum(w.iterations for w in all_waypoints),
        "total_runtime_seconds": total_runtime_seconds,
        "non_finite_result_count": non_finite_result_count,
    }


def failure_reason_summary(trial_results: List[TrialResult]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for trial in trial_results:
        for w in trial.waypoints:
            key = w.failure_reason or "none"
            counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _write_csv(path: Path, fieldnames: List[str], rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_joint_solutions_npz(output_dir: Path, trial_results: List[TrialResult]) -> Path:
    """REPLAY ADDITION: the recorded joint trajectories, as one array the 3D replay can index.

    ``q_solution`` is NaN wherever the waypoint produced no finite solution, so a missing frame
    stays visibly missing instead of silently becoming the home pose. ``trial_index`` records
    which trials this run actually covered, so a partial run is never mistaken for a full one.
    """
    import numpy as np

    n_trials = len(trial_results)
    q = np.full((n_trials, WAYPOINTS_PER_TRIAL, N_JOINTS), np.nan, dtype=np.float64)
    waypoint_success = np.zeros((n_trials, WAYPOINTS_PER_TRIAL), dtype=bool)
    q_finite = np.zeros((n_trials, WAYPOINTS_PER_TRIAL), dtype=bool)
    trial_indices = np.array([t.trial_index for t in trial_results], dtype=np.int32)

    for row, trial in enumerate(trial_results):
        for record in trial.waypoints:
            k = record.waypoint_index
            waypoint_success[row, k] = bool(record.standard_success)
            if record.q_solution is not None:
                q[row, k, :] = record.q_solution
                q_finite[row, k] = True

    path = output_dir / (
        f"{JOINT_SOLUTIONS_NPZ_STEM}_{n_trials}x{WAYPOINTS_PER_TRIAL}x{N_JOINTS}.npz"
    )
    np.savez_compressed(
        path,
        trial_index=trial_indices,
        q_solution=q,
        waypoint_success=waypoint_success,
        q_finite=q_finite,
    )
    return path


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_reports(
    output_dir: Path,
    trial_results: List[TrialResult],
    run_metadata: dict,
    total_runtime_seconds: float,
    position_threshold_mm: float,
    orientation_threshold_deg: float,
) -> None:
    """Write every required output file for a run into ``output_dir``."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    trial_rows = [trial_row(t) for t in trial_results]
    _write_csv(output_dir / "trial_rmse_630.csv", TRIAL_CSV_FIELDS, trial_rows)

    waypoint_rows = [waypoint_row(w) for t in trial_results for w in t.waypoints]
    _write_csv(output_dir / "waypoint_results_126000.csv", WAYPOINT_CSV_FIELDS, waypoint_rows)

    write_joint_solutions_npz(output_dir, trial_results)

    failure_counts = failure_reason_summary(trial_results)
    failure_rows = [
        {"failure_reason": reason, "waypoint_count": count} for reason, count in failure_counts.items()
    ]
    _write_csv(output_dir / "failure_reason_summary.csv", FAILURE_SUMMARY_CSV_FIELDS, failure_rows)

    summary = overall_summary(
        trial_results, total_runtime_seconds, position_threshold_mm, orientation_threshold_deg
    )
    _write_json(output_dir / "overall_summary.json", summary)

    _write_json(output_dir / "run_manifest.json", run_metadata)

    readme = (
        "# kr810_dls_v2 benchmark results\n\n"
        "Output files:\n\n"
        "- `overall_summary.json` -- aggregate metrics over every evaluated waypoint.\n"
        "- `trial_rmse_630.csv` -- one row per evaluated trial (RMSE, success counts).\n"
        "- `waypoint_results_126000.csv` -- one row per evaluated waypoint.\n"
        "- `failure_reason_summary.csv` -- waypoint counts grouped by `failure_reason`.\n"
        "- `trajectory_joint_solutions_<N>x200x7.npz` -- the recorded joint trajectories; "
        "`q_solution` is NaN where no finite solution exists.\n"
        "- `run_manifest.json` -- run configuration, dataset source, and locked-config hash.\n"
        "- `CHECKSUMS.sha256` -- SHA-256 of every other file in this directory.\n\n"
        "Success standard: position_error_m <= 0.0001 AND orientation_error_deg <= 0.1 "
        "(configs/standard.json). `complete_trajectory_success` requires all 200/200 waypoints "
        "of a trial to meet this standard.\n"
    )
    (output_dir / "README_RESULTS.md").write_text(readme, encoding="utf-8")

    checksum_lines = []
    for name in sorted(p.name for p in output_dir.iterdir() if p.is_file()):
        checksum_lines.append(f"{_sha256_file(output_dir / name)}  {name}")
    (output_dir / "CHECKSUMS.sha256").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
