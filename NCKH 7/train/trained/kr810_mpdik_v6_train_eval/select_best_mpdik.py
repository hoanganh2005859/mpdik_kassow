#!/usr/bin/env python
"""CLI: evaluate every checkpoint of a training run and publish the best one.

    python select_best_mpdik.py ^
      --dataset-path    "D:\\...\\KR810_Frozen630_MPDIK_Dataset_v5.0.0" ^
      --training-output "D:\\...\\KR810_MPDIK_V6_TRAINING"

Each periodic checkpoint and ``models/final_model.zip`` is run through the full MPDIK-V6 method
(DLS baseline first, PPO rescue only on failure) on the resolved Dataset V5, deterministically,
over the whole 630 x 200 task set. The checkpoints are then ranked, best first, by:

    1.  complete_trajectory_runs (200/200 waypoints)   larger is better
    2.  successful_waypoints                           larger is better
    3.  ppo_rescued_waypoints                           larger is better
    4.  ppo_unresolved_waypoints                        smaller is better
    5.  mean_attempt_to_success                         smaller is better
    6.  overall_position_rmse_mm                        smaller is better
    7.  overall_orientation_rmse_deg                     smaller is better
    8.  evaluation_runtime_seconds                       smaller is better
    9.  checkpoint_timestep                              smaller is better (tie-break only)

Training reward, losses, entropy, "the last checkpoint" and the seed play no part. The winner is
copied byte-identically to ``models/best_model.zip``.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="select_best_mpdik.py",
        description="Evaluate all MPDIK V6 checkpoints and publish models/best_model.zip.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--training-output", required=True,
                        help="The training output directory (contains checkpoints/ and models/).")
    parser.add_argument(
        "--dataset-path", default=None,
        help="Extracted KR810_Frozen630_MPDIK_Dataset_v5.0.0 directory or frozen_trials_630.npz. "
             "Default: the packaged data_trajectory/ location.",
    )
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--trials", default=None,
                        help="Smoke only: subset of trials, e.g. '0,315,629'. Default: all 630.")
    parser.add_argument("--waypoints", default=None,
                        help="Smoke only: subset of waypoints, e.g. '0-4'. Default: all 200.")
    parser.add_argument("--smoke", action="store_true",
                        help="Mark the selection as a smoke run in the manifests.")
    parser.add_argument("--quiet", action="store_true", help="Do not print per-checkpoint progress.")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    from kr810_mpdik.model_selection import select_best_mpdik
    from kr810_mpdik.smoke_guard import assert_subset_requires_smoke

    trials = _index_list(args.trials, 630)
    waypoints = _index_list(args.waypoints, 200)
    # Fails closed before any checkpoint evaluation starts (V6 prompt section 4.3): a subset
    # selector without --smoke can never produce even a partial official ranking.
    assert_subset_requires_smoke(trials, waypoints, smoke=args.smoke)

    result = select_best_mpdik(
        args.training_output,
        dataset_path=args.dataset_path,
        device=args.device,
        trials=trials,
        waypoints=waypoints,
        smoke=args.smoke,
        verbose=not args.quiet,
    )
    printable = {
        "scope": result["scope"],
        "official_result": result["official_result"],
        "eligible_for_best_model_selection": result["eligible_for_best_model_selection"],
        "published_model_path": result["published_model_path"],
        "published_model_sha256": result["published_model_sha256"],
        "published_model_manifest_path": result["published_model_manifest_path"],
        "source_checkpoint_path": result["source_checkpoint_path"],
        "source_checkpoint_sha256": result["source_checkpoint_sha256"],
        "byte_identical": result["byte_identical"],
        "decisive_criterion": result["selection"]["decisive_criterion"],
        "candidates_evaluated": result["selection"]["candidates_evaluated"],
        "winning_metrics": result["winning_metrics"],
        "reports": result["reports"],
    }
    print(json.dumps(printable, indent=2, sort_keys=True, ensure_ascii=False))
    if not result["official_result"]:
        print(
            "\nsmoke selection only -- published to "
            f"{result['smoke_model_path']} (models/smoke_model/), "
            "NOT models/best_model.zip. Not eligible for best-model selection."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
