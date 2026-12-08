#!/usr/bin/env python
"""CLI: evaluate a KR810-MPDIK-V7-REWARD-ONLY-DLS-FIRST-PPO-RESCUE-20D checkpoint on Dataset V5.

    python evaluate_mpdik.py ^
      --dataset-path "D:\\...\\KR810_Frozen630_MPDIK_Dataset_v5.0.0" ^
      --checkpoint   "D:\\...\\KR810_MPDIK_V7_TRAINING\\models\\best_model.zip" ^
      --output       "D:\\...\\KR810_MPDIK_V7_TRAINING\\best_model_evaluation"

Every trial walks its 200 waypoints in order; ``q_initial`` is used only at the start of the
trial, and each solved waypoint seeds the next. Every waypoint always runs the DLS baseline
first; the PPO checkpoint is only consulted (deterministically) when that baseline fails, for up
to 1000 rescue attempts. There is no stochastic evaluation mode, because a ranked or published
result must be reproducible.

Success is the single standard (position_error_m <= 0.0001 AND orientation_error_deg <= 0.1);
a trial succeeds only at 200/200. There is no CLI flag that can change the threshold. This is
unchanged from V6 -- V7 is a reward-only revision and evaluation never reads the reward.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _index_list(spec, limit):
    """Parse '0,315,629' or '0-4' into a list of indices, or None for 'all'."""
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
        prog="evaluate_mpdik.py",
        description="Evaluate a KR810-MPDIK-V7-REWARD-ONLY-DLS-FIRST-PPO-RESCUE-20D checkpoint (Kassow KR810, Dataset V5).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Success standard: position_error_m <= 0.0001 AND orientation_error_deg <= 0.1.\n"
            "Defined once in configs/standard.json; not changeable from this CLI.\n"
            "Evaluation is always deterministic."
        ),
    )
    parser.add_argument("--checkpoint", required=True,
                        help="Checkpoint zip, its manifest json, or a directory containing one.")
    parser.add_argument(
        "--dataset-path", default=None,
        help="Extracted KR810_Frozen630_MPDIK_Dataset_v5.0.0 directory or frozen_trials_630.npz. "
             "Default: the packaged data_trajectory/ location.",
    )
    parser.add_argument("--output", required=True, help="Directory for the evaluation reports.")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--trials", default=None,
                        help="Subset of trials, e.g. '0,315,629' or '0-9'. Default: all 630.")
    parser.add_argument("--waypoints", default=None,
                        help="Subset of waypoints, e.g. '0-4'. Default: all 200.")
    parser.add_argument("--smoke", action="store_true",
                        help="Mark the run as a smoke evaluation in the manifest.")
    parser.add_argument(
        "--trajectory-log-every", type=int, default=1,
        help="Print one compact trajectory summary line every N completed trials. Default: 1 "
        "(every trial). A summary line always prints regardless of --waypoint-log.",
    )
    parser.add_argument(
        "--waypoint-log", choices=["none", "failures", "all"], default="failures",
        help="Per-waypoint console output: 'none' prints only the per-trial summary; 'failures' "
        "(default) also prints every unresolved waypoint; 'all' prints every waypoint. Never "
        "prints per-PPO-attempt output.",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    from kr810_mpdik.evaluate import evaluate_mpdik
    from kr810_mpdik.smoke_guard import assert_subset_requires_smoke

    trials = _index_list(args.trials, 630)
    waypoints = _index_list(args.waypoints, 200)
    assert_subset_requires_smoke(trials, waypoints, smoke=args.smoke)

    result = evaluate_mpdik(
        args.checkpoint,
        output_dir=args.output,
        dataset_path=args.dataset_path,
        device=args.device,
        deterministic=True,
        trials=trials,
        waypoints=waypoints,
        smoke=args.smoke,
        waypoint_log=args.waypoint_log,
        trajectory_log_every=args.trajectory_log_every,
    )
    print(json.dumps(result["metrics"], indent=2, sort_keys=True, ensure_ascii=False))
    print("\nreports:")
    for name, path in result["reports"].items():
        print(f"  {name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
