#!/usr/bin/env python
"""CLI: train KR810-MPDIK-V7-REWARD-ONLY-DLS-FIRST-PPO-RESCUE-20D on the Kassow KR810 over Dataset V5.

    python train_mpdik.py ^
      --dataset-path "D:\\data\\hoang_anh\\mpdik_6\\KR810_Frozen630_MPDIK_Dataset_v5.0.0" ^
      --output "D:\\data\\hoang_anh\\mpdik_6\\KR810_MPDIK_V7_TRAINING" ^
      --total-timesteps 400000 ^
      --checkpoint-interval-timesteps 51200 ^
      --device cpu

With no ``--dataset-path`` the dataset is read from the packaged default location,
``<PACKAGE_ROOT>/data_trajectory/KR810_Frozen630_MPDIK_Dataset_v5.0.0/frozen_trials_630.npz``.
Pass ``--dataset-path`` to read it from anywhere else (another drive, a Kaggle input directory);
it accepts either the extracted dataset directory or the npz file itself.

Research hyperparameters are locked in ``configs/``. This CLI deliberately exposes NO flag for
the success threshold, the reward formula, the action mapping, the observation schema, the DLS
parameters, the PPO architecture, clip_range, gamma, gae_lambda, or the 1000-attempt-per-failed-
waypoint rescue budget -- and no ``--seed``: the internal reproducibility seed is locked to 11
and the dataset is selected by path only. ``--smoke`` reduces only how many timesteps are
actually run. V7 is a reward-only revision of V6 (same algorithm/dataset/PPO config): it always
trains from scratch by default and refuses to ``--resume`` a V6 (or older) checkpoint, because the
reward schema differs.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="train_mpdik.py",
        description="Train KR810-MPDIK-V7-REWARD-ONLY-DLS-FIRST-PPO-RESCUE-20D (Kassow KR810, Dataset V5, 0.1 mm / 0.1 deg standard).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Success standard: position_error_m <= 0.0001 AND orientation_error_deg <= 0.1.\n"
            "It is defined once in configs/standard.json and cannot be changed from this CLI.\n"
            "There is no --seed flag: the reproducibility seed is locked to 11, and the dataset\n"
            "is chosen exclusively by --dataset-path."
        ),
    )
    parser.add_argument(
        "--dataset-path",
        default=None,
        help=(
            "Path to the extracted KR810_Frozen630_MPDIK_Dataset_v5.0.0 directory, or directly "
            "to frozen_trials_630.npz. Default: data_trajectory/"
            "KR810_Frozen630_MPDIK_Dataset_v5.0.0/frozen_trials_630.npz under the package root."
        ),
    )
    parser.add_argument("--output", required=True, help="Output directory for models and logs.")
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=None,
        help="Total PPO timesteps. Default: configs/mpdik_ppo_v7.json total_timesteps_requested "
        "(400000 -> 401408 actual, because SB3 finishes the 2048-transition rollout it started). "
        "One timestep is one PPO rescue attempt (one absolute seed + one full DLS solve) on a "
        "waypoint whose DLS baseline already failed -- never a whole waypoint.",
    )
    parser.add_argument(
        "--checkpoint-interval-timesteps",
        type=int,
        default=None,
        help="Write a periodic checkpoint every N timesteps. Default: 51200 (25 rollouts).",
    )
    parser.add_argument(
        "--device", default="cpu", choices=["cpu", "cuda", "auto"],
        help="Torch device. Default: cpu (CUDA is never enabled automatically).",
    )
    parser.add_argument(
        "--resume", default=None,
        help="Resume from a checkpoint zip, its manifest json, or a directory containing one.",
    )
    parser.add_argument(
        "--log-frequency", type=int, default=1,
        help="Write a training-log record every N rollouts.",
    )
    parser.add_argument(
        "--trajectory-log-every", type=int, default=1,
        help="Print one compact console line every N completed 200-waypoint trajectories "
        "(one per env). Default: 1 (every trajectory). Never prints per-PPO-attempt and never "
        "changes the scheduler or the rollout.",
    )
    parser.add_argument(
        "--smoke", action="store_true",
        help=(
            "Smoke run: reduce only the number of timesteps to at least 2 * n_steps * n_envs "
            "(two rollouts, at least one PPO update). No algorithm parameter is changed."
        ),
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    from kr810_mpdik.train import train_mpdik

    summary = train_mpdik(
        output_dir=args.output,
        dataset_path=args.dataset_path,
        total_timesteps=args.total_timesteps,
        checkpoint_interval_timesteps=args.checkpoint_interval_timesteps,
        device=args.device,
        resume=args.resume,
        log_frequency=args.log_frequency,
        trajectory_log_every=args.trajectory_log_every,
        smoke=args.smoke,
    )
    printable = {
        k: v
        for k, v in summary.items()
        if k not in ("loss_records", "scheduler_state", "scheduler")
    }
    printable["scheduler"] = {
        k: v
        for k, v in summary["scheduler"].items()
        if k not in ("trial_visit_count", "waypoint_visit_count_per_trial")
    }
    print(json.dumps(printable, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
