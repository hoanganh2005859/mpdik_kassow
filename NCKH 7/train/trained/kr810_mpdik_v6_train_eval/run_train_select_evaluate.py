#!/usr/bin/env python
"""CLI: the whole MPDIK V6 pipeline -- train, select the best checkpoint, evaluate it.

    python run_train_select_evaluate.py ^
      --dataset-path "D:\\...\\KR810_Frozen630_MPDIK_Dataset_v5.0.0" ^
      --output "D:\\data\\hoang_anh\\mpdik_6\\KR810_MPDIK_V6_TRAINING" ^
      --total-timesteps 400000 ^
      --checkpoint-interval-timesteps 51200 ^
      --device cpu

Three stages, in order:

1. **train**   -- PPO-Clip over the fixed 630-trial schedule (one env step = one PPO rescue
                  attempt on a baseline-failed waypoint), periodic checkpoints every 51200
                  timesteps, final model at the end.
2. **select**  -- every checkpoint and the final model are evaluated with the full MPDIK-V6 method
                  (deterministic) and ranked; the winner is copied byte-identically to
                  ``models/best_model.zip``.
3. **evaluate**-- ``models/best_model.zip`` is re-evaluated in full and the report set is written
                  to ``<output>/best_model_evaluation``.

The pipeline then verifies that the final evaluation reproduces the winning checkpoint's
metrics. If it does not, the run reports **FAIL** and does not declare the best model valid.
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

#: Metrics that the final evaluation of best_model.zip must reproduce exactly.
CONSISTENCY_INTEGER_METRICS = (
    "complete_trajectory_runs",
    "failed_trajectory_runs",
    "successful_waypoints",
    "failed_waypoints",
    "non_finite_result_count",
    "ppo_rescued_waypoints",
    "ppo_unresolved_waypoints",
    "non_finite_attempt_count",
    "trials_evaluated",
    "waypoints_evaluated",
)

CONSISTENCY_FLOAT_METRICS = (
    "trajectory_completion_percentage",
    "waypoint_success_percentage",
    "rescue_rate",
    "mean_attempt_to_success",
    "overall_position_rmse_mm",
    "overall_orientation_rmse_deg",
    "mean_dls_iterations",
    "median_dls_iterations",
    "p95_dls_iterations",
)

FLOAT_TOLERANCE = 1e-9


def _index_list(spec, limit):
    if spec is None:
        return None
    out = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, stop = part.split("-", 1)
            out.extend(range(int(start), int(stop) + 1))
        else:
            out.append(int(part))
    for value in out:
        if not (0 <= value < limit):
            raise SystemExit(f"index {value} out of range [0, {limit})")
    return out


def compare_metrics(expected: dict, actual: dict):
    """Return the list of metric mismatches between the winner and the final evaluation."""
    problems = []
    for key in CONSISTENCY_INTEGER_METRICS:
        want, got = expected.get(key), actual.get(key)
        if want is None or got is None:
            continue
        if int(want) != int(got):
            problems.append(f"{key}: winning checkpoint {want} != final evaluation {got}")
    for key in CONSISTENCY_FLOAT_METRICS:
        want, got = expected.get(key), actual.get(key)
        if want is None or got is None:
            continue
        want, got = float(want), float(got)
        if math.isinf(want) and math.isinf(got):
            continue
        if not math.isclose(want, got, rel_tol=FLOAT_TOLERANCE, abs_tol=FLOAT_TOLERANCE):
            problems.append(f"{key}: winning checkpoint {want} != final evaluation {got}")
    return problems


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_train_select_evaluate.py",
        description="Train MPDIK V6, select the best checkpoint, evaluate it, and package the "
                     "single best-model artifact ZIP.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset-path", default=None,
        help="Extracted KR810_Frozen630_MPDIK_Dataset_v5.0.0 directory or frozen_trials_630.npz. "
             "Default: the packaged data_trajectory/ location.",
    )
    parser.add_argument("--output", required=True, help="Training/evaluation output directory.")
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--checkpoint-interval-timesteps", type=int, default=None)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--resume", default=None, help="Resume training from a checkpoint.")
    parser.add_argument("--trials", default=None,
                        help="Smoke only: subset of trials for the evaluation stages.")
    parser.add_argument("--waypoints", default=None,
                        help="Smoke only: subset of waypoints for the evaluation stages.")
    parser.add_argument("--smoke", action="store_true",
                        help="Smoke pipeline: fewer timesteps and (optionally) a task subset. "
                             "Never a research result.")
    parser.add_argument(
        "--keep-intermediates", action="store_true",
        help="Do not delete periodic checkpoints / checkpoint_evaluations / final_model.zip "
             "after the best-model artifact ZIP has been built and verified. Default: deleted.",
    )
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    from kr810_mpdik.artifact_packaging import package_best_model_artifact
    from kr810_mpdik.evaluate import evaluate_mpdik
    from kr810_mpdik.model_selection import select_best_mpdik
    from kr810_mpdik.smoke_guard import assert_subset_requires_smoke
    from kr810_mpdik.train import train_mpdik

    output = Path(args.output)
    trials = _index_list(args.trials, 630)
    waypoints = _index_list(args.waypoints, 200)
    verbose = not args.quiet

    # Fails closed before stage 1 even starts (V6 prompt section 4.3): a subset selector without
    # --smoke can never produce even a partial official ranking.
    assert_subset_requires_smoke(trials, waypoints, smoke=args.smoke)

    if verbose:
        print("=" * 70)
        print("STAGE 1/4  training")
        print("=" * 70, flush=True)
    training_summary = train_mpdik(
        output_dir=output,
        dataset_path=args.dataset_path,
        total_timesteps=args.total_timesteps,
        checkpoint_interval_timesteps=args.checkpoint_interval_timesteps,
        device=args.device,
        resume=args.resume,
        smoke=args.smoke,
    )

    if verbose:
        print("=" * 70)
        print("STAGE 2/4  evaluating every checkpoint and selecting the best model")
        print("=" * 70, flush=True)
    selection = select_best_mpdik(
        output,
        dataset_path=args.dataset_path,
        device=args.device,
        trials=trials,
        waypoints=waypoints,
        smoke=args.smoke,
        verbose=verbose,
    )

    if verbose:
        print("=" * 70)
        print(f"STAGE 3/4  final evaluation of {selection['published_model_path']}")
        print("=" * 70, flush=True)
    evaluation_dir = output / ("best_model_evaluation" if selection["scope"] == "official"
                                else "smoke_model_evaluation")
    final = evaluate_mpdik(
        selection["published_model_path"],
        output_dir=evaluation_dir,
        dataset_path=args.dataset_path,
        device=args.device,
        deterministic=True,
        trials=trials,
        waypoints=waypoints,
        smoke=args.smoke,
    )

    problems = compare_metrics(selection["winning_metrics"], final["metrics"])
    status = "PASS" if not problems else "FAIL"

    from kr810_mpdik.reporting import write_json

    if selection["scope"] != "official":
        # V6 prompt sections 4.3/9.3: a smoke (or subset) run can never produce the official
        # best-model artifact ZIP, no matter how clean its own metrics look.
        if verbose:
            print("=" * 70)
            print("STAGE 4/4  SKIPPED -- smoke/subset selection, official artifact not built")
            print("=" * 70, flush=True)
        report = {
            "pipeline_status": status,
            "evaluation_scope": "smoke_subset",
            "official_result": False,
            "eligible_for_best_model_selection": False,
            "requested_total_timesteps": training_summary["requested_total_timesteps"],
            "actual_total_timesteps": training_summary["actual_total_timesteps"],
            "rollout_size": training_summary["rollout_size"],
            "number_of_completed_rollouts": training_summary["number_of_completed_rollouts"],
            "minibatches_per_epoch": training_summary["minibatches_per_epoch"],
            "optimizer_updates": training_summary["optimizer_updates"],
            "checkpoint_count": training_summary["checkpoint_count"],
            "dataset_npz_path": training_summary["dataset_npz_path"],
            "dataset_npz_sha256": training_summary["dataset_npz_sha256"],
            "smoke_model_path": selection["smoke_model_path"],
            "smoke_model_sha256": selection["smoke_model_sha256"],
            "source_checkpoint_path": selection["source_checkpoint_path"],
            "source_checkpoint_sha256": selection["source_checkpoint_sha256"],
            "smoke_model_byte_identical_to_checkpoint": selection["byte_identical"],
            "winning_checkpoint_metrics": selection["winning_metrics"],
            "final_evaluation_metrics": final["metrics"],
            "final_evaluation_dir": str(evaluation_dir),
            "metric_consistency_problems": problems,
            "artifact_zip_path": None,
            "artifact_note": "smoke/subset selection -- official artifact intentionally not built",
        }
        write_json(output / "pipeline_summary.json", report)
        print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))
        print(
            "\nsmoke/subset pipeline finished -- published to "
            f"{selection['smoke_model_path']}, NOT models/best_model.zip; "
            "the official best-model artifact was intentionally not built."
        )
        return 0 if not problems else 1

    if verbose:
        print("=" * 70)
        print("STAGE 4/4  packaging the best-model artifact ZIP")
        print("=" * 70, flush=True)
    artifact = package_best_model_artifact(
        output,
        dataset_path=args.dataset_path,
        device=args.device,
        keep_intermediates=args.keep_intermediates,
        smoke=False,
        trials=None,
        waypoints=None,
    )

    report = {
        "pipeline_status": status,
        "evaluation_scope": "full_dataset",
        "official_result": True,
        "eligible_for_best_model_selection": True,
        "requested_total_timesteps": training_summary["requested_total_timesteps"],
        "actual_total_timesteps": training_summary["actual_total_timesteps"],
        "rollout_size": training_summary["rollout_size"],
        "number_of_completed_rollouts": training_summary["number_of_completed_rollouts"],
        "minibatches_per_epoch": training_summary["minibatches_per_epoch"],
        "optimizer_updates": training_summary["optimizer_updates"],
        "checkpoint_count": training_summary["checkpoint_count"],
        "dataset_npz_path": training_summary["dataset_npz_path"],
        "dataset_npz_sha256": training_summary["dataset_npz_sha256"],
        "best_model_path": selection["best_model_path"],
        "best_model_sha256": selection["best_model_sha256"],
        "source_checkpoint_path": selection["source_checkpoint_path"],
        "source_checkpoint_sha256": selection["source_checkpoint_sha256"],
        "best_model_byte_identical_to_checkpoint": selection["byte_identical"],
        "winning_checkpoint_metrics": selection["winning_metrics"],
        "final_evaluation_metrics": final["metrics"],
        "final_evaluation_dir": str(evaluation_dir),
        "metric_consistency_problems": problems,
        "artifact_zip_path": artifact["artifact_zip_path"],
        "artifact_sha256": artifact["artifact_sha256"],
        "artifact_bytes": artifact["artifact_bytes"],
        "artifact_kept_intermediates": artifact["kept_intermediates"],
    }

    write_json(output / "pipeline_summary.json", report)
    print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))

    if problems:
        print("\nFAIL: the final evaluation of best_model.zip did not reproduce the winning "
              "checkpoint's metrics:")
        for problem in problems:
            print(f"  - {problem}")
        print("The best model is NOT declared valid.")
        return 1

    print("\nPASS: final evaluation reproduces the winning checkpoint's metrics.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
