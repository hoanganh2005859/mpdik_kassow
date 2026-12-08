"""MPDIK-PPO-DLS training CLI.

    python -m srpdik.cli.train_mpdik --dataset-root <DATASET_ROOT> \
        --config configs/mpdik_train_600k.json --output runs/mpdik/train_600k --seed 11

Refusals, all before any training starts: ``frozen_test`` in any form (split, path marker, or
config value), a dataset root that fails structural/protected-content validation, and any MPDIK
config policy violation (see ``srpdik.mpdik_config``). Never trains against ``validation``.

Exit codes: ``0`` success, ``2`` a refusal or configuration error.
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from srpdik.exceptions import SRPDIKError
from srpdik.mpdik_constants import METHOD_NAME

EXIT_OK = 0
EXIT_REFUSED = 2

_FROZEN_MARKERS = ("frozen_test", "frozen-test", "eval_frozen", "frozen_public")


def _screen_dataset_root(dataset_root: Path) -> None:
    text = str(dataset_root).lower()
    for marker in _FROZEN_MARKERS:
        if marker in text:
            raise SRPDIKError(
                f"refusing --dataset-root {dataset_root}: path contains a frozen marker ({marker!r})"
            )
    if not dataset_root.is_dir():
        raise SRPDIKError(f"--dataset-root is not a directory: {dataset_root}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m srpdik.cli.train_mpdik",
        description=f"Train the {METHOD_NAME} policy on the development split (Point-IK by default).",
    )
    parser.add_argument("--dataset-root", type=Path, required=True, help="Dataset v2 public root.")
    parser.add_argument(
        "--config", default="mpdik_ppo_paper.json", help="MPDIK PPO config file (name or path)."
    )
    parser.add_argument(
        "--observation-config", default="mpdik_observation_18d.json", help="Observation config."
    )
    parser.add_argument("--action-config", default="mpdik_action_absolute.json", help="Action config.")
    parser.add_argument("--reward-config", default="mpdik_reward_paper.json", help="Reward config.")
    parser.add_argument("--env-config", default="mpdik_env.json", help="Environment config.")
    parser.add_argument("--output", type=Path, required=True, help="Run output directory.")
    parser.add_argument("--seed", type=int, default=None, help="Override the PPO seed.")
    parser.add_argument("--n-envs", type=int, default=None, help="Override the number of envs.")
    parser.add_argument("--total-timesteps", type=int, default=None, help="Override the timestep budget.")
    parser.add_argument("--checkpoint-every", type=int, default=None, help="Checkpoint interval (timesteps).")
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate config/dataset only, do not train."
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        _screen_dataset_root(args.dataset_root)

        from srpdik.mpdik_config import load_mpdik_full_config

        config = load_mpdik_full_config(
            observation_path=args.observation_config,
            action_path=args.action_config,
            reward_path=args.reward_config,
            env_path=args.env_config,
            ppo_path=args.config,
        )
        if config.environment.training_mode and config.environment.split != "development":
            raise SRPDIKError("training_mode configs may only read the development split")
    except SRPDIKError as exc:
        print(f"[REFUSED] {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_REFUSED

    print(f"method:        {METHOD_NAME}")
    print(f"dataset root:  {args.dataset_root}")
    print(f"task mode:     {config.environment.task_mode}")
    print(f"split:         {config.environment.split}")
    print(f"observation:   {config.observation.schema_version} (hash {config.observation.config_hash[:12]})")
    print(f"ppo config:    {args.config} (hash {config.ppo.config_hash[:12]})")
    print(f"seed:          {args.seed if args.seed is not None else config.ppo.seed}")
    print(
        "timesteps:     "
        f"requested={args.total_timesteps or config.ppo.total_timesteps_requested}"
    )
    print(f"output:        {args.output}\n")

    if args.dry_run:
        print("dry run: configuration and dataset validated, nothing trained")
        return EXIT_OK

    from srpdik.training.mpdik_trainer import train_mpdik

    try:
        summary = train_mpdik(
            args.dataset_root,
            config,
            output_dir=args.output,
            total_timesteps=args.total_timesteps,
            n_envs=args.n_envs,
            checkpoint_every=args.checkpoint_every,
        )
    except SRPDIKError as exc:
        print(f"[REFUSED] {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_REFUSED

    print(
        f"\ntrained: requested={summary['total_timesteps_requested']} "
        f"actual={summary['total_timesteps_actual']} timesteps"
    )
    print(f"final model:   {summary['final_model_path']}")
    print(f"manifest:      {summary['final_model_manifest_path']}")
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
