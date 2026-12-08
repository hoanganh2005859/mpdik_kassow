#!/usr/bin/env python
"""Sequential DLS baseline census for MPDIK-V6 (V6 prompt section 4.5/13). PPO is never used.

Unlike ``scripts/point_ik_dls_diagnostic.py`` (which solves each probed waypoint independently
from its trial's own ``q_initial``), this script propagates the DLS baseline **sequentially**
through every waypoint of every trial, exactly the way the training environment and the evaluator
seed each waypoint's baseline solve::

    q_seed,0 = q_initial
    for waypoint k in 0 .. waypoints_per_trial - 1:
        q_solution,k = solve_dls_until_converged(q_seed,k, target[k]).q_solution
        q_seed,k+1   = q_solution,k     # even when waypoint k's baseline FAILED, as long as
                                         # q_solution is finite -- the trajectory never stops or
                                         # rolls back on a finite failure (V6 prompt section 4.5)

This is the only way to measure a *trajectory's* real baseline-failure rate: how often PPO rescue
would actually be needed if PPO were disabled, and how the DLS solver's own error drifts across a
sequence of finite failures. It is not the same question `point_ik_dls_diagnostic.py` answers
(whether the solver can converge at all, from a clean q_initial seed).

Uses the exact same locked configs the training/evaluation pipeline uses --
``configs/standard.json`` (via ``srpdik.mpdik_constants``) and ``configs/dls_locked.json`` -- and
never imports anything from ``srpdik.training`` / ``stable_baselines3``: PPO is not merely "not
called", it is not even importable from this script's own import graph.

Output (``--output-dir``, default ``baseline_census/``):

    baseline_census_summary.json
    baseline_waypoint_results_<N>.csv          one row per (trial, waypoint) evaluated
    baseline_trajectory_summary_<T>.csv        one row per trial evaluated
    baseline_joint_solutions_<T>x<W>x7.npz     q_solution, waypoint_success (T, W[, 7])

``--smoke`` evaluates a small fixed subset (4 trials x 20 waypoints) for a fast pipeline check;
without it, the full 630 trials x 200 waypoints = 126000 waypoints are scanned (long-running).
A smoke run's summary is labeled ``census_scope: "smoke_subset"`` and is never a substitute for
the full census.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sequential_dls_baseline_census.py",
        description="Sequential DLS baseline census (PPO disabled) over Dataset V5.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset-path", default=None,
        help="Extracted KR810_Frozen630_MPDIK_Dataset_v5.0.0 directory or frozen_trials_630.npz. "
             "Default: the packaged data_trajectory/ location.",
    )
    parser.add_argument(
        "--output-dir", default="baseline_census",
        help="Directory for the census reports. Default: ./baseline_census",
    )
    parser.add_argument(
        "--smoke", action="store_true",
        help="Evaluate a small fixed subset (4 trials x 20 waypoints) instead of the full "
             "630 x 200. Never a substitute for the full census.",
    )
    parser.add_argument(
        "--smoke-trials", type=int, default=4, help="Trial count for --smoke. Default: 4.",
    )
    parser.add_argument(
        "--smoke-waypoints", type=int, default=20, help="Waypoint count for --smoke. Default: 20.",
    )
    return parser


def _percentile(values, pct: float) -> float:
    if not values:
        return float("nan")
    return float(np.percentile(np.asarray(values, dtype=np.float64), pct))


def run_census(*, dataset_path, output_dir: Path, smoke: bool, smoke_trials: int, smoke_waypoints: int) -> dict:
    from srpdik.dls.locked_config import load_locked_dls_config, locked_config_hash
    from srpdik.dls.solver import solve_dls_until_converged
    from srpdik.kinematics.model_loader import load_model_context
    from srpdik.kinematics.quaternion_utils import quaternion_wxyz_to_matrix
    from srpdik.mpdik_config import load_mpdik_full_config
    from kr810_mpdik.dataset_path_resolver import resolve_dataset_path
    from kr810_mpdik.dataset_v5_loader import load_dataset_v5
    from kr810_mpdik.reporting import write_csv, write_json

    config = load_mpdik_full_config()
    config.assert_standard_consistency()
    model_context = load_model_context()
    dls_config = load_locked_dls_config()
    dataset = load_dataset_v5(resolve_dataset_path(dataset_path))

    num_trials_full = int(config.environment.num_trials)
    waypoints_per_trial_full = int(config.environment.waypoints_per_trial)

    if smoke:
        trial_list = list(range(min(smoke_trials, num_trials_full)))
        waypoint_count = min(smoke_waypoints, waypoints_per_trial_full)
    else:
        trial_list = list(range(num_trials_full))
        waypoint_count = waypoints_per_trial_full

    output_dir.mkdir(parents=True, exist_ok=True)

    waypoint_rows = []
    trajectory_rows = []
    all_iterations = []
    all_solve_times_ms = []
    failure_reason_counts: dict = {}
    first_failure_per_trial: dict = {}
    successful_waypoints = 0
    failed_waypoints = 0
    complete_trajectory_runs = 0

    q_solution_grid = np.full((len(trial_list), waypoint_count, 7), np.nan, dtype=np.float64)
    waypoint_success_grid = np.zeros((len(trial_list), waypoint_count), dtype=bool)

    started = time.time()
    for row_index, trial_index in enumerate(trial_list):
        q_seed = np.asarray(dataset.q_initial[trial_index], dtype=np.float64).copy()
        trial_successes = 0
        trial_iterations = []
        trial_first_failure_waypoint = None

        for waypoint_index in range(waypoint_count):
            target_position = np.asarray(
                dataset.target_position[trial_index][waypoint_index], dtype=np.float64
            )
            target_quaternion = np.asarray(
                dataset.target_quaternion_wxyz[trial_index][waypoint_index], dtype=np.float64
            )
            target_rotation = quaternion_wxyz_to_matrix(target_quaternion)

            result = solve_dls_until_converged(
                model_context, q_seed, target_position, target_rotation, dls_config
            )

            finite = bool(result.is_finite())
            if result.success:
                successful_waypoints += 1
                trial_successes += 1
            else:
                failed_waypoints += 1
                if trial_first_failure_waypoint is None:
                    trial_first_failure_waypoint = waypoint_index
                reason = result.failure_reason or "unknown"
                failure_reason_counts[reason] = failure_reason_counts.get(reason, 0) + 1

            all_iterations.append(int(result.iterations))
            all_solve_times_ms.append(float(result.solve_time_ms))
            trial_iterations.append(int(result.iterations))

            waypoint_rows.append({
                "trial_index": int(trial_index),
                "waypoint_index": int(waypoint_index),
                "baseline_success": bool(result.success),
                "dls_iterations": int(result.iterations),
                "position_error_mm": float(result.position_error_m) * 1000.0,
                "orientation_error_deg": float(result.orientation_error_deg),
                "dls_solve_time_ms": float(result.solve_time_ms),
                "dls_failure_reason": result.failure_reason or "",
                "q_solution_finite": finite,
            })

            if finite:
                q_solution_grid[row_index, waypoint_index, :] = result.q_solution
                waypoint_success_grid[row_index, waypoint_index] = bool(result.success)
                # V6 prompt section 4.5: propagate sequentially even on a finite failure -- the
                # trajectory never stops and never rolls back on a finite baseline failure.
                q_seed = np.asarray(result.q_solution, dtype=np.float64).copy()
            else:
                # A non-finite baseline result cannot seed the next waypoint; keep the last finite
                # seed instead of propagating NaN/Inf through the rest of the trial.
                waypoint_success_grid[row_index, waypoint_index] = False

        trajectory_complete = trial_successes == waypoint_count
        if trajectory_complete:
            complete_trajectory_runs += 1
        if trial_first_failure_waypoint is not None:
            first_failure_per_trial[str(trial_index)] = int(trial_first_failure_waypoint)

        trajectory_rows.append({
            "trial_index": int(trial_index),
            "waypoints_evaluated": int(waypoint_count),
            "successful_waypoints": int(trial_successes),
            "failed_waypoints": int(waypoint_count - trial_successes),
            "trajectory_complete": bool(trajectory_complete),
            "first_failure_waypoint": (
                int(trial_first_failure_waypoint) if trial_first_failure_waypoint is not None else -1
            ),
            "mean_iterations": float(np.mean(trial_iterations)) if trial_iterations else float("nan"),
        })

        print(
            f"[{row_index + 1}/{len(trial_list)}] trial {trial_index}: "
            f"{trial_successes}/{waypoint_count} baseline successes"
            f"{' (COMPLETE)' if trajectory_complete else ''}",
            flush=True,
        )

    elapsed_seconds = time.time() - started
    evaluated_waypoints = len(waypoint_rows)
    evaluated_trials = len(trial_list)
    waypoint_success_rate = successful_waypoints / evaluated_waypoints if evaluated_waypoints else 0.0
    complete_trajectory_rate = complete_trajectory_runs / evaluated_trials if evaluated_trials else 0.0

    # V6 prompt section 13: throughput estimates for PPO training, derived (not measured) from
    # this census's own baseline solve-time distribution -- a rescue attempt is also one full DLS
    # solve, so the baseline's own mean solve time is used as the per-attempt cost proxy.
    baseline_failure_rate = 1.0 - waypoint_success_rate
    mean_solve_time_ms = float(np.mean(all_solve_times_ms)) if all_solve_times_ms else float("nan")
    scanned_waypoints_per_ppo_transition = (
        evaluated_waypoints / failed_waypoints if failed_waypoints else None
    )
    estimated_time_per_2048_step_rollout_seconds = (
        2048 * mean_solve_time_ms / 1000.0 if np.isfinite(mean_solve_time_ms) else float("nan")
    )

    summary = {
        "package": "kr810_mpdik_v6",
        "method": "sequential_dls_baseline_census",
        "ppo_used": False,
        "census_scope": "smoke_subset" if smoke else "full_census",
        "dataset_role": "fixed_mpdik_training_and_evaluation_task_set",
        "dataset_npz_sha256": dataset.npz_sha256,
        "dls_config_hash": locked_config_hash(),
        "standard_config_hash": config.component_hashes["standard"],
        "evaluated_trials": evaluated_trials,
        "evaluated_waypoints": evaluated_waypoints,
        "successful_waypoints": successful_waypoints,
        "failed_waypoints": failed_waypoints,
        "waypoint_success_rate": waypoint_success_rate,
        "baseline_failure_rate": baseline_failure_rate,
        "complete_trajectory_runs": complete_trajectory_runs,
        "complete_trajectory_rate": complete_trajectory_rate,
        "failure_reason_counts": failure_reason_counts,
        "mean_iterations": float(np.mean(all_iterations)) if all_iterations else float("nan"),
        "p95_iterations": _percentile(all_iterations, 95.0),
        "mean_solve_time_ms": mean_solve_time_ms,
        "p95_solve_time_ms": _percentile(all_solve_times_ms, 95.0),
        "first_failure_per_trial": first_failure_per_trial,
        "rescue_episodes_available": failed_waypoints,
        "scanned_waypoints_per_ppo_transition": scanned_waypoints_per_ppo_transition,
        "estimated_time_per_2048_step_rollout_seconds": estimated_time_per_2048_step_rollout_seconds,
        "estimated_time_per_2048_step_rollout_note": (
            "derived from this census's own mean baseline solve time; a real rollout's actual "
            "cost also depends on how many waypoints must be scanned before a PPO transition is "
            "even available (scanned_waypoints_per_ppo_transition), not measured by running PPO."
        ),
        "census_wall_time_seconds": elapsed_seconds,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    waypoint_csv_path = output_dir / f"baseline_waypoint_results_{evaluated_waypoints}.csv"
    trajectory_csv_path = output_dir / f"baseline_trajectory_summary_{evaluated_trials}.csv"
    npz_path = output_dir / f"baseline_joint_solutions_{evaluated_trials}x{waypoint_count}x7.npz"
    summary_path = output_dir / "baseline_census_summary.json"

    write_csv(
        waypoint_csv_path,
        [
            "trial_index", "waypoint_index", "baseline_success", "dls_iterations",
            "position_error_mm", "orientation_error_deg", "dls_solve_time_ms",
            "dls_failure_reason", "q_solution_finite",
        ],
        waypoint_rows,
    )
    write_csv(
        trajectory_csv_path,
        [
            "trial_index", "waypoints_evaluated", "successful_waypoints", "failed_waypoints",
            "trajectory_complete", "first_failure_waypoint", "mean_iterations",
        ],
        trajectory_rows,
    )
    np.savez_compressed(
        npz_path,
        q_solution=q_solution_grid,
        waypoint_success=waypoint_success_grid,
        trial_indices=np.asarray(trial_list, dtype=np.int64),
    )
    write_json(summary_path, summary)

    summary["reports"] = {
        "baseline_census_summary.json": str(summary_path),
        "baseline_waypoint_results.csv": str(waypoint_csv_path),
        "baseline_trajectory_summary.csv": str(trajectory_csv_path),
        "baseline_joint_solutions.npz": str(npz_path),
    }
    return summary


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    output_dir = Path(args.output_dir)

    print("=" * 88)
    print("KR810-MPDIK-V6 sequential DLS baseline census (PPO disabled)")
    print("=" * 88)
    print(f"scope = {'smoke_subset' if args.smoke else 'full_census (630 x 200 = 126000 waypoints)'}")

    summary = run_census(
        dataset_path=args.dataset_path,
        output_dir=output_dir,
        smoke=args.smoke,
        smoke_trials=args.smoke_trials,
        smoke_waypoints=args.smoke_waypoints,
    )

    print("\n" + "=" * 88)
    print(f"evaluated_trials               = {summary['evaluated_trials']}")
    print(f"evaluated_waypoints            = {summary['evaluated_waypoints']}")
    print(f"waypoint_success_rate          = {summary['waypoint_success_rate']:.6f}")
    print(f"baseline_failure_rate          = {summary['baseline_failure_rate']:.6f}")
    print(f"complete_trajectory_runs       = {summary['complete_trajectory_runs']}/{summary['evaluated_trials']}")
    print(f"rescue_episodes_available      = {summary['rescue_episodes_available']}")
    scanned_ratio = summary["scanned_waypoints_per_ppo_transition"]
    print(f"scanned_waypoints_per_ppo_transition = {scanned_ratio:.4f}" if scanned_ratio is not None
          else "scanned_waypoints_per_ppo_transition = n/a (zero baseline failures in this scope)")
    rollout_eta = summary["estimated_time_per_2048_step_rollout_seconds"]
    print(f"estimated_time_per_2048_step_rollout_seconds = {rollout_eta:.4f}" if np.isfinite(rollout_eta)
          else "estimated_time_per_2048_step_rollout_seconds = n/a")
    print(f"census_wall_time_seconds       = {summary['census_wall_time_seconds']:.2f}")
    print("=" * 88)
    for name, path in summary["reports"].items():
        print(f"  {name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
