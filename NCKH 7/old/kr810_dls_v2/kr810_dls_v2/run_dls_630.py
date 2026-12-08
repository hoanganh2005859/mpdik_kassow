#!/usr/bin/env python
"""kr810_dls_v2 runtime CLI: run the locked pure-DLS solver over Dataset V5 (630 trials).

Success is judged solely by the single "standard" test declared in configs/standard.json
(position_error_m <= 0.0001 AND orientation_error_deg <= 0.1). This threshold cannot be
overridden by any command-line flag -- there is no --position-threshold, --orientation-threshold,
--tier, or --success-tier option, and none will be added.

Example:
    python run_dls_630.py ^
      --dataset "D:\\data\\hoang_anh\\mpdik_6\\KR810_Frozen630_MPDIK_Dataset_v5.0.0.zip" ^
      --output "D:\\data\\hoang_anh\\mpdik_6\\KR810_DLS_V2_RESULTS_0p1mm_0p1deg"
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from kr810_dls.dataset_v5_loader import load_dataset_v5  # noqa: E402
from kr810_dls.evaluator import evaluate_trial  # noqa: E402
from kr810_dls.reporting import write_reports  # noqa: E402
from srpdik.dls.locked_config import load_locked_dls_config, locked_config_hash  # noqa: E402
from srpdik.dls.standard_success import (  # noqa: E402
    ORIENTATION_THRESHOLD_DEG,
    POSITION_THRESHOLD_M,
)
from srpdik.kinematics.model_loader import load_model_context  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Run the locked KR810 pure-DLS solver over Dataset V5 (630 trials x 200 waypoints "
            "each), scored against the single 'standard' success definition (0.1 mm / 0.1 deg)."
        )
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to the Dataset V5 zip, its extracted directory, or frozen_trials_630.npz",
    )
    parser.add_argument("--output", required=True, help="Output directory for the CSV/JSON reports")
    parser.add_argument(
        "--start-trial", type=int, default=0, help="First trial index to evaluate (inclusive, default 0)"
    )
    parser.add_argument(
        "--end-trial",
        type=int,
        default=None,
        help="Last trial index to evaluate (exclusive); default is the dataset's trial count",
    )
    parser.add_argument(
        "--max-trials",
        type=int,
        default=None,
        help="Evaluate at most this many trials starting at --start-trial",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Shortcut for evaluating a single trial as a quick sanity check (not a research result)",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Allow writing into a non-empty --output directory"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Allow writing into an existing --output directory without requiring --overwrite",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    output_dir = Path(args.output)
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite and not args.resume:
        print(f"error: output directory is not empty: {output_dir} (use --overwrite)", file=sys.stderr)
        return 2

    dls_config = load_locked_dls_config()
    config_hash = locked_config_hash()
    model_context = load_model_context()
    dataset = load_dataset_v5(args.dataset)

    num_trials = int(dataset.trial_index.shape[0])
    start = args.start_trial
    end = args.end_trial if args.end_trial is not None else num_trials
    if args.smoke:
        end = min(end, start + 1)
    elif args.max_trials is not None:
        end = min(end, start + args.max_trials)

    if not (0 <= start < end <= num_trials):
        print(f"error: invalid trial range [{start}, {end}) for {num_trials} trials", file=sys.stderr)
        return 2

    trial_results = []
    run_start = time.perf_counter()
    for trial_index in range(start, end):
        result = evaluate_trial(
            model_context,
            dls_config,
            trial_index,
            dataset.q_initial[trial_index],
            dataset.target_position[trial_index],
            dataset.target_quaternion_wxyz[trial_index],
        )
        trial_results.append(result)
        print(
            f"trial {trial_index}: {result.successful_waypoints}/200 waypoints, "
            f"complete_trajectory_success={result.complete_trajectory_success}"
        )
    total_runtime_seconds = time.perf_counter() - run_start

    run_metadata = {
        "package_name": "kr810_dls_v2",
        "dataset_source_path": str(Path(args.dataset).resolve()),
        "dls_config_hash": config_hash,
        "standard_position_threshold_m": POSITION_THRESHOLD_M,
        "standard_orientation_threshold_deg": ORIENTATION_THRESHOLD_DEG,
        "trial_range_start": start,
        "trial_range_end": end,
        "trials_evaluated": end - start,
        "smoke": bool(args.smoke),
        "total_runtime_seconds": total_runtime_seconds,
    }

    write_reports(
        output_dir,
        trial_results,
        run_metadata,
        total_runtime_seconds,
        position_threshold_mm=POSITION_THRESHOLD_M * 1000.0,
        orientation_threshold_deg=ORIENTATION_THRESHOLD_DEG,
    )

    print(f"wrote reports to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
