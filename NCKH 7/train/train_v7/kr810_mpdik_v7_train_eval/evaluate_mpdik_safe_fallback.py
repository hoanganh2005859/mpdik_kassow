#!/usr/bin/env python
"""CLI for KR810-MPDIK-V7 safe-fallback evaluation on Dataset V5."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _index_list(spec, limit):
    """Parse '0,315,629' or '0-4' into indices; None means all."""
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
        prog="evaluate_mpdik_safe_fallback.py",
        description=(
            "Evaluate a KR810-MPDIK-V7 checkpoint with safe fallback: baseline success first; "
            "otherwise deterministic PPO + full-DLS rescue; after complete rescue failure choose "
            "the best finite result among baseline, rescue and q_waypoint_start."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Success standard is locked: position_error_m <= 0.0001 AND "
            "orientation_error_deg <= 0.1. Evaluation is deterministic."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Checkpoint zip, its manifest json, or a directory containing the checkpoint pair.",
    )
    parser.add_argument(
        "--dataset-path",
        default=None,
        help=(
            "Extracted KR810_Frozen630_MPDIK_Dataset_v5.0.0 directory or "
            "frozen_trials_630.npz. Default: packaged data_trajectory location."
        ),
    )
    parser.add_argument("--output", required=True, help="Directory for evaluation reports.")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument(
        "--trials",
        default=None,
        help="Subset of trials, for example '0,108,109' or '108-110'. Default: all 630.",
    )
    parser.add_argument(
        "--waypoints",
        default=None,
        help="Subset of waypoints, for example '30-45'. Default: all 200.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Required whenever --trials or --waypoints selects a subset.",
    )
    parser.add_argument(
        "--waypoint-log",
        default="failures",
        choices=["none", "failures", "all"],
        help="Console waypoint logging mode.",
    )
    parser.add_argument(
        "--trajectory-log-every",
        type=int,
        default=1,
        help="Print one trajectory summary every N evaluated trials.",
    )
    parser.add_argument(
        "--max-ppo-attempts",
        type=int,
        default=None,
        help=(
            "Evaluation-only cap for PPO+DLS rescue attempts per failed waypoint. "
            "Default: use the locked project value (normally 1000). Example: 100."
        ),
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    from kr810_mpdik.evaluate_safe_fallback import evaluate_mpdik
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
        trajectory_log_every=max(1, int(args.trajectory_log_every)),
        max_ppo_attempts=args.max_ppo_attempts,
    )

    print(json.dumps(result["metrics"], indent=2, sort_keys=True, ensure_ascii=False))
    print("\nreports:")
    for name, path in result["reports"].items():
        print(f"  {name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
