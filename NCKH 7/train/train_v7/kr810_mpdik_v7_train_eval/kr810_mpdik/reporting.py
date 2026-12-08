"""Report writing for MPDIK V7 training, checkpoint evaluation and model selection.

Plain ``csv`` and ``json`` from the standard library -- no pandas, no pyarrow. Every success
figure written here comes from the single standard ``position_error_m <= 0.0001 AND
orientation_error_deg <= 0.1``; nothing in this module re-derives success from a threshold of its
own, and this dataset is never called "held-out", "unseen" or a "generalization test" anywhere in
these reports -- it is the fixed 630 x 200 task set used for training and controlled
DLS-vs-MPDIK comparison.

The evaluation report set mirrors the V1-V5 benchmark report layout so results stay directly
comparable, extended with the V5-specific rescue columns (V5 spec section 16): baseline
diagnostics, PPO rescue usage/attempts/success, the best-failure candidate that gets propagated
when a waypoint stays unresolved, and a new ``rescue_attempt_summary.csv`` breaking down how many
attempts rescues actually took::

    overall_summary.json
    waypoint_results_126000.csv
    trial_rmse_630.csv
    trajectory_run_rmse_630.csv
    unique_trajectory_rmse_210.csv
    successful_trajectory_runs.csv
    failed_trajectory_runs.csv
    failure_reason_summary.csv
    rescue_attempt_summary.csv
    run_manifest.json
    README_RESULTS.md
    CHECKSUMS.sha256
"""

import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Union

import numpy as np

from srpdik.mpdik_constants import METHOD_NAME, METHOD_VERSION, REWARD_SCHEMA_VERSION
from srpdik.utils.json_io import dump_json

#: V6 spec section 12: filename of the full-dataset joint-solution export.
TRAJECTORY_SOLUTIONS_NPZ_FILENAME = "trajectory_joint_solutions_630x200x7.npz"

#: V6 spec section 12: waypoint_results_126000.csv must store q1..q7 of the selected solution as
#: separate columns (not only the joined ``q_solution`` string).
Q_SOLUTION_COLUMNS = ("q1", "q2", "q3", "q4", "q5", "q6", "q7")

WAYPOINT_FIELDS = (
    "trial_index",
    "source_trajectory_id",
    "waypoint_index",
    "q_waypoint_start",
    "baseline_success",
    "baseline_dls_iterations",
    "baseline_position_error_mm",
    "baseline_orientation_error_deg",
    "ppo_rescue_used",
    "ppo_attempts_used",
    "ppo_rescue_success",
    "successful_attempt_index",
    "q_solution",
) + Q_SOLUTION_COLUMNS + (
    "waypoint_success",
    "waypoint_source",
    "best_candidate_attempt_index",
    "best_candidate_primary_score",
    "q_best_candidate",
    "position_error_mm",
    "orientation_error_deg",
    "non_finite_attempts",
    # V6 prompt section 4.7: distinct, unambiguous solve-time fields (baseline vs. rescue vs.
    # waypoint-total), plus the pre-4.7 "dls_solve_time_ms" alias kept for back-compat readers.
    "baseline_dls_solve_time_ms",
    "rescue_last_dls_solve_time_ms",
    "rescue_total_dls_solve_time_ms",
    "waypoint_total_solver_time_ms",
    "dls_solve_time_ms",
)

#: Vector-valued fields flattened to ``;``-joined strings for the CSV writer.
_WAYPOINT_VECTOR_FIELDS = ("q_waypoint_start", "q_solution", "q_best_candidate")

TRIAL_RMSE_FIELDS = (
    "trial_index",
    "source_trajectory_id",
    "waypoints_evaluated",
    "successful_waypoints",
    "failed_waypoints",
    "waypoint_success_percentage",
    "complete_trajectory_success",
    "first_failed_waypoint",
    "position_rmse_mm_all_waypoints",
    "orientation_rmse_deg_all_waypoints",
    "mean_position_error_mm",
    "mean_orientation_error_deg",
    "maximum_position_error_mm",
    "maximum_orientation_error_deg",
    "baseline_successful_waypoints",
    "ppo_rescue_used_count",
    "ppo_rescued_waypoints",
    "ppo_unresolved_waypoints",
    "mean_ppo_attempts_used",
    "non_finite_attempts_total",
)

UNIQUE_TRAJECTORY_FIELDS = (
    "source_trajectory_id",
    "trial_indices",
    "trials_evaluated",
    "complete_trajectory_runs",
    "waypoint_success_percentage",
    "position_rmse_mm_all_waypoints",
    "orientation_rmse_deg_all_waypoints",
    "mean_position_error_mm",
    "mean_orientation_error_deg",
    "ppo_rescued_waypoints",
    "ppo_unresolved_waypoints",
)

FAILURE_REASON_FIELDS = (
    "failure_reason",
    "waypoint_count",
    "affected_trials",
    "first_trial_index",
    "first_waypoint_index",
    "mean_position_error_mm",
    "mean_orientation_error_deg",
    "mean_ppo_attempts_used",
)

RESCUE_ATTEMPT_SUMMARY_FIELDS = (
    "bucket",
    "attempts_range",
    "waypoint_count",
    "resolved_count",
    "unresolved_count",
)

CHECKPOINT_RANKING_FIELDS = (
    "rank",
    "checkpoint_name",
    "timestep",
    "complete_trajectory_runs",
    "successful_waypoints",
    "ppo_rescued_waypoints",
    "rescue_rate",
    "ppo_unresolved_waypoints",
    "mean_attempt_to_success",
    "non_finite_attempt_count",
    "overall_position_rmse_mm",
    "overall_orientation_rmse_deg",
    "evaluation_runtime_seconds",
    "checkpoint_sha256",
)

OVERALL_SUMMARY_FILENAME = "overall_summary.json"
EVALUATION_SUMMARY_FILENAME = "evaluation_summary.csv"
TRIAL_RMSE_FILENAME = "trial_rmse_630.csv"
TRAJECTORY_RUN_RMSE_FILENAME = "trajectory_run_rmse_630.csv"
UNIQUE_TRAJECTORY_RMSE_FILENAME = "unique_trajectory_rmse_210.csv"
SUCCESSFUL_TRAJECTORY_RUNS_FILENAME = "successful_trajectory_runs.csv"
FAILED_TRAJECTORY_RUNS_FILENAME = "failed_trajectory_runs.csv"
WAYPOINT_RESULTS_FILENAME = "waypoint_results_126000.csv"
FAILURE_REASON_FILENAME = "failure_reason_summary.csv"
RESCUE_ATTEMPT_SUMMARY_FILENAME = "rescue_attempt_summary.csv"
RUN_MANIFEST_FILENAME = "run_manifest.json"
README_RESULTS_FILENAME = "README_RESULTS.md"
CHECKSUMS_FILENAME = "CHECKSUMS.sha256"

_ATTEMPT_BUCKETS = (
    ("1-10", 1, 10),
    ("11-50", 11, 50),
    ("51-100", 51, 100),
    ("101-300", 101, 300),
    ("301-1000", 301, 1000),
)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def format_duration_hhmmss(seconds: float) -> str:
    """A non-negative duration as ``HH:MM:SS`` (hours may exceed 24). Used by the train/evaluate
    trajectory-progress console lines (V7 spec section 9/10) -- logging only, never read back by
    any algorithm or metric.
    """
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_clock_hhmmss(unix_time: float) -> str:
    """A Unix timestamp as a local wall-clock ``HH:MM:SS`` -- used for the evaluate progress
    line's ``ETA`` field (V7 spec section 10): an estimated clock time, not a duration.
    """
    return datetime.fromtimestamp(unix_time).strftime("%H:%M:%S")


def write_csv(path: Union[str, Path], fieldnames: Sequence[str], rows: Iterable[dict]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return out


def write_json(path: Union[str, Path], payload: dict) -> Path:
    dump_json(path, payload)
    return Path(path)


def write_text(path: Union[str, Path], text: str) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return out


def _percentile(values: Sequence[float], fraction: float) -> float:
    """Nearest-rank percentile of an already-collected sample. 0.0 for an empty sample."""
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 0.0
    rank = max(1, math.ceil(fraction * len(ordered)))
    return float(ordered[min(rank, len(ordered)) - 1])


def _median(values: Sequence[float]) -> float:
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 0.0
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[middle])
    return float((ordered[middle - 1] + ordered[middle]) / 2.0)


def _rmse(values: Sequence[float]) -> float:
    finite = [float(v) for v in values if math.isfinite(float(v))]
    if not finite:
        return float("inf")
    return float(math.sqrt(sum(v * v for v in finite) / len(finite)))


def _format_q_vector(q) -> str:
    """Serialize a 7-vector for a CSV cell: ``;``-joined, full float precision."""
    if q is None:
        return ""
    return ";".join(f"{float(v):.17g}" for v in q)


def load_source_trajectory_mapping(dataset_directory: Union[str, Path]) -> Dict[int, str]:
    """``{trial_index: source_trajectory_id}`` from Dataset V5's own ``audit/source_mapping.csv``.

    Read-only: this never modifies the dataset. Falls back to ``str(trial_index)`` for any trial
    missing from the mapping (e.g. if the audit file is not present in a stripped-down dataset
    copy), so reporting never fails outright over a missing convenience column.
    """
    mapping_path = Path(dataset_directory) / "audit" / "source_mapping.csv"
    mapping: Dict[int, str] = {}
    if not mapping_path.is_file():
        return mapping
    with mapping_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            try:
                mapping[int(row["trial_index"])] = str(row["source_trajectory_id"])
            except (KeyError, ValueError):
                continue
    return mapping


def summarize_trials(
    waypoint_rows: List[dict],
    waypoints_per_trial: int,
    trajectory_map: Optional[Dict[int, str]] = None,
) -> List[dict]:
    """Fold per-waypoint rows into one row per trial. A trial is complete only at N/N."""
    trajectory_map = trajectory_map or {}
    by_trial: Dict[int, List[dict]] = {}
    for row in waypoint_rows:
        by_trial.setdefault(int(row["trial_index"]), []).append(row)

    summaries = []
    for trial_index in sorted(by_trial):
        rows = sorted(by_trial[trial_index], key=lambda r: int(r["waypoint_index"]))
        succeeded = sum(1 for r in rows if r.get("waypoint_success", r.get("success")))
        failed = len(rows) - succeeded
        failures = [
            int(r["waypoint_index"]) for r in rows if not r.get("waypoint_success", r.get("success"))
        ]
        position_mm = [float(r["position_error_mm"]) for r in rows]
        orientation_deg = [float(r["orientation_error_deg"]) for r in rows]
        baseline_successful = sum(1 for r in rows if r.get("baseline_success"))
        rescue_used = sum(1 for r in rows if r.get("ppo_rescue_used"))
        rescued = sum(1 for r in rows if r.get("ppo_rescue_success"))
        unresolved = sum(
            1 for r in rows if r.get("ppo_rescue_used") and not r.get("ppo_rescue_success")
        )
        attempts_used = [int(r.get("ppo_attempts_used", 0)) for r in rows if r.get("ppo_rescue_used")]
        non_finite_total = sum(int(r.get("non_finite_attempts", 0)) for r in rows)
        summaries.append(
            {
                "trial_index": trial_index,
                "source_trajectory_id": trajectory_map.get(trial_index, str(trial_index)),
                "waypoints_evaluated": len(rows),
                "successful_waypoints": succeeded,
                "failed_waypoints": failed,
                "waypoint_success_percentage": (100.0 * succeeded / len(rows)) if rows else 0.0,
                "complete_trajectory_success": bool(
                    succeeded == int(waypoints_per_trial) and len(rows) == int(waypoints_per_trial)
                ),
                "first_failed_waypoint": (min(failures) if failures else -1),
                "position_rmse_mm_all_waypoints": _rmse(position_mm),
                "orientation_rmse_deg_all_waypoints": _rmse(orientation_deg),
                "mean_position_error_mm": (sum(position_mm) / len(position_mm)) if position_mm else 0.0,
                "mean_orientation_error_deg": (
                    sum(orientation_deg) / len(orientation_deg) if orientation_deg else 0.0
                ),
                "maximum_position_error_mm": max(position_mm, default=0.0),
                "maximum_orientation_error_deg": max(orientation_deg, default=0.0),
                "baseline_successful_waypoints": baseline_successful,
                "ppo_rescue_used_count": rescue_used,
                "ppo_rescued_waypoints": rescued,
                "ppo_unresolved_waypoints": unresolved,
                "mean_ppo_attempts_used": (
                    sum(attempts_used) / len(attempts_used) if attempts_used else 0.0
                ),
                "non_finite_attempts_total": non_finite_total,
            }
        )
    return summaries


def unique_trajectory_rows(trial_rows: List[dict], waypoint_rows: List[dict]) -> List[dict]:
    """Fold the per-trial rows into one row per unique ``source_trajectory_id`` (210 rows)."""
    by_trajectory: Dict[str, List[dict]] = {}
    for row in trial_rows:
        by_trajectory.setdefault(str(row["source_trajectory_id"]), []).append(row)

    waypoints_by_trial: Dict[int, List[dict]] = {}
    for row in waypoint_rows:
        waypoints_by_trial.setdefault(int(row["trial_index"]), []).append(row)

    out = []
    for trajectory_id in sorted(by_trajectory):
        trials = by_trajectory[trajectory_id]
        trial_indices = sorted(int(t["trial_index"]) for t in trials)
        all_waypoints = [w for t in trial_indices for w in waypoints_by_trial.get(t, [])]
        position_mm = [float(w["position_error_mm"]) for w in all_waypoints]
        orientation_deg = [float(w["orientation_error_deg"]) for w in all_waypoints]
        successful_waypoints = sum(1 for w in all_waypoints if w.get("waypoint_success", w.get("success")))
        out.append(
            {
                "source_trajectory_id": trajectory_id,
                "trial_indices": ";".join(str(t) for t in trial_indices),
                "trials_evaluated": len(trials),
                "complete_trajectory_runs": sum(1 for t in trials if t["complete_trajectory_success"]),
                "waypoint_success_percentage": (
                    100.0 * successful_waypoints / len(all_waypoints) if all_waypoints else 0.0
                ),
                "position_rmse_mm_all_waypoints": _rmse(position_mm),
                "orientation_rmse_deg_all_waypoints": _rmse(orientation_deg),
                "mean_position_error_mm": (sum(position_mm) / len(position_mm)) if position_mm else 0.0,
                "mean_orientation_error_deg": (
                    sum(orientation_deg) / len(orientation_deg) if orientation_deg else 0.0
                ),
                "ppo_rescued_waypoints": sum(1 for w in all_waypoints if w.get("ppo_rescue_success")),
                "ppo_unresolved_waypoints": sum(
                    1 for w in all_waypoints if w.get("ppo_rescue_used") and not w.get("ppo_rescue_success")
                ),
            }
        )
    return out


def failure_reason_rows(waypoint_rows: List[dict]) -> List[dict]:
    """One row per DLS failure reason among *unresolved* waypoints: how many, which trials, and
    the average errors / attempts spent.
    """
    buckets: Dict[str, List[dict]] = {}
    for row in waypoint_rows:
        if row.get("waypoint_success", row.get("success")):
            continue
        reason = str(row.get("dls_failure_reason") or "unknown")
        buckets.setdefault(reason, []).append(row)

    out = []
    for reason in sorted(buckets):
        rows = buckets[reason]
        trials = sorted({int(r["trial_index"]) for r in rows})
        positions = [
            float(r["position_error_mm"]) for r in rows if math.isfinite(float(r["position_error_mm"]))
        ]
        orientations = [
            float(r["orientation_error_deg"])
            for r in rows
            if math.isfinite(float(r["orientation_error_deg"]))
        ]
        attempts = [int(r.get("ppo_attempts_used", 0)) for r in rows]
        first = min(rows, key=lambda r: (int(r["trial_index"]), int(r["waypoint_index"])))
        out.append(
            {
                "failure_reason": reason,
                "waypoint_count": len(rows),
                "affected_trials": len(trials),
                "first_trial_index": int(first["trial_index"]),
                "first_waypoint_index": int(first["waypoint_index"]),
                "mean_position_error_mm": (
                    sum(positions) / len(positions) if positions else float("inf")
                ),
                "mean_orientation_error_deg": (
                    sum(orientations) / len(orientations) if orientations else float("inf")
                ),
                "mean_ppo_attempts_used": (sum(attempts) / len(attempts)) if attempts else 0.0,
            }
        )
    return out


def rescue_attempt_rows(waypoint_rows: List[dict]) -> List[dict]:
    """One row per attempt-count bucket (V5 spec section 16): how many rescued waypoints landed
    in each bucket by ``ppo_attempts_used``, split into resolved (PPO success) vs unresolved.
    """
    rows = [r for r in waypoint_rows if r.get("ppo_rescue_used")]
    out = []
    for name, low, high in _ATTEMPT_BUCKETS:
        bucketed = [r for r in rows if low <= int(r.get("ppo_attempts_used", 0)) <= high]
        resolved = sum(1 for r in bucketed if r.get("ppo_rescue_success"))
        out.append(
            {
                "bucket": f"rescue_attempt_{name.replace('-', '_to_')}",
                "attempts_range": name,
                "waypoint_count": len(bucketed),
                "resolved_count": resolved,
                "unresolved_count": len(bucketed) - resolved,
            }
        )
    return out


def build_overall_metrics(
    waypoint_rows: List[dict],
    *,
    waypoints_per_trial: int,
    evaluation_runtime_seconds: float = 0.0,
    trajectory_map: Optional[Dict[int, str]] = None,
) -> dict:
    """The complete metric block for one checkpoint evaluation (also the V5 ranking input,
    V5 spec section 17).
    """
    trial_rows = summarize_trials(waypoint_rows, waypoints_per_trial, trajectory_map)
    total_waypoints = len(waypoint_rows)
    successful = sum(1 for r in waypoint_rows if r.get("waypoint_success", r.get("success")))
    failed = total_waypoints - successful
    non_finite = sum(1 for r in waypoint_rows if r.get("non_finite_result"))
    complete_trials = sum(1 for r in trial_rows if r["complete_trajectory_success"])
    failed_trials = len(trial_rows) - complete_trials

    baseline_successful = sum(1 for r in waypoint_rows if r.get("baseline_success"))
    baseline_failed = total_waypoints - baseline_successful
    ppo_rescue_used = sum(1 for r in waypoint_rows if r.get("ppo_rescue_used"))
    ppo_rescued = sum(1 for r in waypoint_rows if r.get("ppo_rescue_success"))
    ppo_unresolved = sum(
        1 for r in waypoint_rows if r.get("ppo_rescue_used") and not r.get("ppo_rescue_success")
    )
    rescue_rate = (ppo_rescued / ppo_rescue_used) if ppo_rescue_used else 0.0
    attempts_used = [int(r.get("ppo_attempts_used", 0)) for r in waypoint_rows if r.get("ppo_rescue_used")]
    attempt_to_success = [
        int(r["successful_attempt_index"]) for r in waypoint_rows if r.get("ppo_rescue_success")
    ]
    non_finite_attempt_count = sum(int(r.get("non_finite_attempts", 0)) for r in waypoint_rows)

    baseline_iterations = [int(r.get("baseline_dls_iterations", 0)) for r in waypoint_rows]
    # V6 prompt section 4.7: prefer the unambiguous total-solver-time field (baseline + every
    # rescue attempt's own DLS solve); fall back to the legacy "dls_solve_time_ms" alias for a
    # record that predates this field (e.g. a hand-built test fixture).
    solve_times = [
        float(r["waypoint_total_solver_time_ms"]) if "waypoint_total_solver_time_ms" in r
        else float(r.get("dls_solve_time_ms", 0.0))
        for r in waypoint_rows
    ]
    position_errors_mm = [float(r["position_error_mm"]) for r in waypoint_rows]
    orientation_errors_deg = [float(r["orientation_error_deg"]) for r in waypoint_rows]

    return {
        "standard_name": "standard",
        "standard_position_threshold_m": 0.0001,
        "standard_position_threshold_mm": 0.1,
        "standard_orientation_threshold_deg": 0.1,
        "comparison_operator": "<=",
        "success_requires_both": True,

        "trials_evaluated": len(trial_rows),
        "waypoints_evaluated": total_waypoints,
        "waypoints_per_trial": int(waypoints_per_trial),

        "complete_trajectory_runs": complete_trials,
        "failed_trajectory_runs": failed_trials,
        "trajectory_completion_percentage": (
            100.0 * complete_trials / len(trial_rows) if trial_rows else 0.0
        ),

        "successful_waypoints": successful,
        "failed_waypoints": failed,
        "waypoint_success_percentage": (
            100.0 * successful / total_waypoints if total_waypoints else 0.0
        ),

        "overall_position_rmse_mm": _rmse(position_errors_mm),
        "overall_orientation_rmse_deg": _rmse(orientation_errors_deg),

        "baseline_successful_waypoints": baseline_successful,
        "baseline_failed_waypoints": baseline_failed,
        "failed_waypoints_exposed_to_ppo": baseline_failed,
        "ppo_rescue_used_count": ppo_rescue_used,
        "ppo_rescued_waypoints": ppo_rescued,
        "ppo_unresolved_waypoints": ppo_unresolved,
        "rescue_rate": rescue_rate,
        "mean_attempts_per_failed_waypoint": (
            sum(attempts_used) / len(attempts_used) if attempts_used else 0.0
        ),
        "median_attempts_per_failed_waypoint": _median(attempts_used),
        "p95_attempts_per_failed_waypoint": _percentile(attempts_used, 0.95),
        "mean_attempt_to_success": (
            sum(attempt_to_success) / len(attempt_to_success) if attempt_to_success else 0.0
        ),
        "median_attempt_to_success": _median(attempt_to_success),
        "p95_attempt_to_success": _percentile(attempt_to_success, 0.95),
        "non_finite_attempt_count": non_finite_attempt_count,

        "mean_dls_iterations": (
            sum(baseline_iterations) / len(baseline_iterations) if baseline_iterations else 0.0
        ),
        "median_dls_iterations": _median(baseline_iterations),
        "p95_dls_iterations": _percentile(baseline_iterations, 0.95),
        "maximum_dls_iterations": max(baseline_iterations, default=0),
        "mean_dls_solve_time_ms": (sum(solve_times) / len(solve_times) if solve_times else 0.0),
        "p95_dls_solve_time_ms": _percentile(solve_times, 0.95),
        "non_finite_result_count": non_finite,

        "evaluation_runtime_seconds": float(evaluation_runtime_seconds),
        "generated_utc": utc_now(),
    }


def render_results_readme(metrics: dict, manifest: dict) -> str:
    """The human-readable summary shipped next to the CSVs."""
    def value(key, default="n/a"):
        return metrics.get(key, manifest.get(key, default))

    return f"""# MPDIK V7 evaluation results

Method: **{METHOD_NAME}** (version `{METHOD_VERSION}`, reward schema `{REWARD_SCHEMA_VERSION}`) --
every waypoint always runs a full DLS baseline first; PPO is only ever consulted after that
baseline fails, proposing an absolute joint seed for one full-DLS rescue attempt at a time, up to
1000 attempts, stopping at the first success. Every waypoint below was solved by the full method:
the PPO checkpoint *and* the locked DLS solver, on the Dataset V5 task set resolved from the
dataset path.

This dataset (KR810_Frozen630_MPDIK_Dataset_v5.0.0) is a **fixed training and evaluation task
set** used for controlled DLS-vs-MPDIK comparison. It is not held-out, unseen, or a
generalization test.

## Run

| field | value |
| --- | --- |
| checkpoint | `{value('checkpoint_name')}` |
| checkpoint SHA-256 | `{value('checkpoint_sha256')}` |
| timestep | {value('timestep')} |
| deterministic policy | {manifest.get('deterministic_policy', True)} |
| dataset | `{manifest.get('dataset_npz_path', 'n/a')}` |
| dataset SHA-256 | `{manifest.get('dataset_npz_sha256', 'n/a')}` |
| trials evaluated | {value('trials_evaluated')} |
| waypoints evaluated | {value('waypoints_evaluated')} |
| generated (UTC) | {value('generated_utc')} |

## Success standard

A waypoint succeeds if and only if **both** hold:

```
position_error_m      <= 0.0001   (0.1 mm)
orientation_error_deg <= 0.1
```

A trial counts as a complete trajectory run only at **200/200** successful waypoints.
A baseline-success waypoint is never called a "PPO success" -- PPO is not called for it at all.

## Results

| metric | value |
| --- | --- |
| complete trajectory runs | {value('complete_trajectory_runs')} |
| failed trajectory runs | {value('failed_trajectory_runs')} |
| trajectory completion % | {value('trajectory_completion_percentage')} |
| successful waypoints | {value('successful_waypoints')} |
| failed waypoints | {value('failed_waypoints')} |
| waypoint success % | {value('waypoint_success_percentage')} |
| baseline-successful waypoints | {value('baseline_successful_waypoints')} |
| waypoints exposed to PPO rescue | {value('failed_waypoints_exposed_to_ppo')} |
| PPO-rescued waypoints | {value('ppo_rescued_waypoints')} |
| PPO-unresolved waypoints | {value('ppo_unresolved_waypoints')} |
| rescue rate | {value('rescue_rate')} |
| mean attempts per failed waypoint | {value('mean_attempts_per_failed_waypoint')} |
| mean attempt-to-success | {value('mean_attempt_to_success')} |
| non-finite attempt count | {value('non_finite_attempt_count')} |
| position RMSE (mm), all waypoints | {value('overall_position_rmse_mm')} |
| orientation RMSE (deg), all waypoints | {value('overall_orientation_rmse_deg')} |
| mean baseline DLS iterations | {value('mean_dls_iterations')} |
| evaluation runtime (s) | {value('evaluation_runtime_seconds')} |

## Files

| file | contents |
| --- | --- |
| `{EVALUATION_SUMMARY_FILENAME}` | the metric block above, one row |
| `{OVERALL_SUMMARY_FILENAME}` | the metric block above, machine-readable |
| `{TRIAL_RMSE_FILENAME}` | one row per trial: RMSE, success counts, rescue usage |
| `{TRAJECTORY_RUN_RMSE_FILENAME}` | one row per trajectory run (== one row per trial in this dataset) |
| `{UNIQUE_TRAJECTORY_RMSE_FILENAME}` | one row per unique source trajectory (210), averaged over its 3 start variants |
| `{SUCCESSFUL_TRAJECTORY_RUNS_FILENAME}` | trial rows that completed 200/200 |
| `{FAILED_TRAJECTORY_RUNS_FILENAME}` | trial rows that did not complete 200/200 |
| `{WAYPOINT_RESULTS_FILENAME}` | one row per evaluated waypoint |
| `{FAILURE_REASON_FILENAME}` | unresolved waypoints grouped by the propagated DLS failure reason |
| `{RESCUE_ATTEMPT_SUMMARY_FILENAME}` | rescued/unresolved waypoint counts by attempts-used bucket |
| `{RUN_MANIFEST_FILENAME}` | checkpoint / dataset / config identity of this evaluation |
| `{CHECKSUMS_FILENAME}` | SHA-256 of every file in this directory |

{'**SMOKE RUN -- a subset of trials/waypoints. Not a research result.**' if manifest.get('smoke') else ''}
"""


def write_checksums(directory: Union[str, Path], filename: str = CHECKSUMS_FILENAME) -> Path:
    """SHA-256 every file in ``directory`` (except the checksum file itself)."""
    root = Path(directory)
    target = root / filename
    lines = []
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.name != filename):
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        lines.append(f"{digest.hexdigest()}  {path.relative_to(root).as_posix()}")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def _csv_ready_waypoint_row(row: dict) -> dict:
    """Flatten a waypoint record's joint vectors into CSV-safe strings, and split the selected
    solution's ``q_solution`` into separate ``q1..q7`` columns (V6 spec section 12).
    """
    flat = dict(row)
    q_solution = row.get("q_solution")
    if q_solution is not None:
        for name, value in zip(Q_SOLUTION_COLUMNS, q_solution):
            flat[name] = float(value)
    for key in _WAYPOINT_VECTOR_FIELDS:
        if key in flat:
            flat[key] = _format_q_vector(flat[key])
    return flat


def build_trajectory_solutions_arrays(
    waypoint_rows: List[dict], *, num_trials: int, waypoints_per_trial: int
) -> Dict[str, np.ndarray]:
    """The full-dataset joint-solution export (V6 spec section 12).

    Returns a dict with exactly::

        q_solution        (num_trials, waypoints_per_trial, 7)   float64
        waypoint_success   (num_trials, waypoints_per_trial)       bool
        waypoint_source    (num_trials, waypoints_per_trial)       <U40 string
        attempts_used      (num_trials, waypoints_per_trial)       int32

    Every waypoint must appear exactly once (``trial_index``, ``waypoint_index`` pair); a missing
    cell is a hard error, not silently zero-filled, so a partial evaluation can never be mistaken
    for a complete one.
    """
    q_solution = np.full((num_trials, waypoints_per_trial, 7), np.nan, dtype=np.float64)
    waypoint_success = np.zeros((num_trials, waypoints_per_trial), dtype=bool)
    waypoint_source = np.full((num_trials, waypoints_per_trial), "", dtype="<U40")
    attempts_used = np.full((num_trials, waypoints_per_trial), -1, dtype=np.int32)
    filled = np.zeros((num_trials, waypoints_per_trial), dtype=bool)

    for row in waypoint_rows:
        t = int(row["trial_index"])
        k = int(row["waypoint_index"])
        if not (0 <= t < num_trials and 0 <= k < waypoints_per_trial):
            continue
        q = row.get("q_solution")
        if q is not None:
            q_solution[t, k, :] = np.asarray(q, dtype=np.float64)
        waypoint_success[t, k] = bool(row.get("waypoint_success", row.get("success", False)))
        waypoint_source[t, k] = str(row.get("waypoint_source", ""))
        attempts_used[t, k] = int(row.get("ppo_attempts_used", 0))
        filled[t, k] = True

    if not np.all(filled):
        missing = int(np.count_nonzero(~filled))
        raise ValueError(
            f"build_trajectory_solutions_arrays: {missing} (trial, waypoint) cell(s) never "
            "received a record -- refusing to export a partial trajectory-solutions array"
        )

    return {
        "q_solution": q_solution,
        "waypoint_success": waypoint_success,
        "waypoint_source": waypoint_source,
        "attempts_used": attempts_used,
    }


def write_trajectory_solutions_npz(
    path: Union[str, Path], waypoint_rows: List[dict], *, num_trials: int, waypoints_per_trial: int
) -> Path:
    """Write ``trajectory_joint_solutions_630x200x7.npz`` (V6 spec section 12)."""
    arrays = build_trajectory_solutions_arrays(
        waypoint_rows, num_trials=num_trials, waypoints_per_trial=waypoints_per_trial
    )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **arrays)
    return out


def write_evaluation_reports(
    output_dir: Union[str, Path],
    waypoint_rows: List[dict],
    *,
    waypoints_per_trial: int,
    metrics: dict,
    manifest: dict,
    trajectory_map: Optional[Dict[int, str]] = None,
) -> Dict[str, str]:
    """Write the full evaluation report set and return a name -> path map."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    trial_rows = summarize_trials(waypoint_rows, waypoints_per_trial, trajectory_map)
    successful_trials = [r for r in trial_rows if r["complete_trajectory_success"]]
    failed_trials = [r for r in trial_rows if not r["complete_trajectory_success"]]
    unique_rows = unique_trajectory_rows(trial_rows, waypoint_rows)
    csv_waypoint_rows = [_csv_ready_waypoint_row(r) for r in waypoint_rows]

    paths = {
        EVALUATION_SUMMARY_FILENAME: str(
            write_csv(out / EVALUATION_SUMMARY_FILENAME, list(metrics.keys()), [metrics])
        ),
        OVERALL_SUMMARY_FILENAME: str(write_json(out / OVERALL_SUMMARY_FILENAME, metrics)),
        TRIAL_RMSE_FILENAME: str(
            write_csv(out / TRIAL_RMSE_FILENAME, TRIAL_RMSE_FIELDS, trial_rows)
        ),
        TRAJECTORY_RUN_RMSE_FILENAME: str(
            write_csv(out / TRAJECTORY_RUN_RMSE_FILENAME, TRIAL_RMSE_FIELDS, trial_rows)
        ),
        UNIQUE_TRAJECTORY_RMSE_FILENAME: str(
            write_csv(out / UNIQUE_TRAJECTORY_RMSE_FILENAME, UNIQUE_TRAJECTORY_FIELDS, unique_rows)
        ),
        SUCCESSFUL_TRAJECTORY_RUNS_FILENAME: str(
            write_csv(out / SUCCESSFUL_TRAJECTORY_RUNS_FILENAME, TRIAL_RMSE_FIELDS, successful_trials)
        ),
        FAILED_TRAJECTORY_RUNS_FILENAME: str(
            write_csv(out / FAILED_TRAJECTORY_RUNS_FILENAME, TRIAL_RMSE_FIELDS, failed_trials)
        ),
        WAYPOINT_RESULTS_FILENAME: str(
            write_csv(out / WAYPOINT_RESULTS_FILENAME, WAYPOINT_FIELDS, csv_waypoint_rows)
        ),
        FAILURE_REASON_FILENAME: str(
            write_csv(
                out / FAILURE_REASON_FILENAME,
                FAILURE_REASON_FIELDS,
                failure_reason_rows(waypoint_rows),
            )
        ),
        RESCUE_ATTEMPT_SUMMARY_FILENAME: str(
            write_csv(
                out / RESCUE_ATTEMPT_SUMMARY_FILENAME,
                RESCUE_ATTEMPT_SUMMARY_FIELDS,
                rescue_attempt_rows(waypoint_rows),
            )
        ),
        RUN_MANIFEST_FILENAME: str(
            write_json(out / RUN_MANIFEST_FILENAME, {**manifest, "summary": metrics})
        ),
        README_RESULTS_FILENAME: str(
            write_text(out / README_RESULTS_FILENAME, render_results_readme(metrics, manifest))
        ),
    }
    paths[CHECKSUMS_FILENAME] = str(write_checksums(out))
    return paths


def write_checkpoint_ranking_reports(
    output_dir: Union[str, Path],
    ranked: List[dict],
    *,
    payload: dict,
) -> Dict[str, str]:
    """Write the all-checkpoint evaluation table and the ranking decision."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for position, metrics in enumerate(ranked, start=1):
        row = {"rank": position}
        row.update({k: metrics.get(k, "") for k in CHECKPOINT_RANKING_FIELDS if k != "rank"})
        rows.append(row)
    return {
        "checkpoint_evaluations.csv": str(
            write_csv(out / "checkpoint_evaluations.csv", CHECKPOINT_RANKING_FIELDS, rows)
        ),
        "checkpoint_evaluations.json": str(
            write_json(out / "checkpoint_evaluations.json", payload)
        ),
    }


def append_training_log(path: Union[str, Path], record: dict) -> Path:
    """Append one JSON-lines training-log record."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
    return out
