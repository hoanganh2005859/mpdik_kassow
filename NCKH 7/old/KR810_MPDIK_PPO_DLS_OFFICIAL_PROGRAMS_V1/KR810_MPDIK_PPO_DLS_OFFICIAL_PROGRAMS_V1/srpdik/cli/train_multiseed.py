"""Multi-seed curriculum training CLI -- Session 4A, Kaggle-facing.

    python -m srpdik.cli.train_multiseed \\
        --config configs/ppo_kaggle_locked.json \\
        --curriculum configs/kaggle_curriculum.json \\
        --dataset-root <DATASET_ROOT> \\
        --output-root <OUTPUT_ROOT> \\
        --seeds 11 22 33 --max-stage 128 --allow-long-training

Each seed in ``--seeds`` gets its own output directory (``<output-root>/seed_<seed>``), its own
model, optimizer state, normalization statistics, curriculum state and RNG stream -- nothing is
shared between seeds. The curriculum ladder is always ``configs/kaggle_curriculum.json``'s stages
truncated to ``horizon <= --max-stage`` (default 128): h400 is not merely gated at runtime, it is
simply absent from the curriculum unless ``--max-stage 400`` is passed, and even then a failed
h128 gate stops the curriculum before h400 is ever reached (the same rollback/stop mechanism
every other stage uses).

Section 24 compute control: this command always prints the resolved timesteps/seed-count/horizon
before doing anything, and refuses to actually run unless either the request is within the local
dry-run envelope (<=128 timesteps, 1 seed, horizon<=8) or ``--allow-long-training`` is passed
explicitly. ``--dry-run`` validates every seed's first-stage assembly and stops before training.
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from srpdik.constants import SPLIT_DEVELOPMENT
from srpdik.data.split_guard import assert_split_access_allowed
from srpdik.exceptions import SRPDIKError

EXIT_OK = 0
EXIT_RUN_FAILED = 1
EXIT_REFUSED = 2

_FROZEN_MARKERS = ("frozen_test", "frozen-test", "eval_frozen", "frozen_public")


def _screen_dataset_root(dataset_root: Path) -> None:
    text = str(dataset_root).lower()
    for marker in _FROZEN_MARKERS:
        if marker in text:
            raise SRPDIKError(
                f"refusing --dataset-root {dataset_root}: the path contains a frozen marker "
                f"({marker!r}). Training may only read the development split."
            )
    assert_split_access_allowed(SPLIT_DEVELOPMENT, path=dataset_root, training_mode=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m srpdik.cli.train_multiseed",
        description="Run the locked SR-PPO-DLS curriculum across multiple seeds.",
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/ppo_kaggle_locked.json"),
        help="Locked train-v1.0.0 config (default: configs/ppo_kaggle_locked.json).",
    )
    parser.add_argument(
        "--curriculum", type=Path, default=Path("configs/kaggle_curriculum.json"),
        help="Curriculum file to truncate/scale per run (default: configs/kaggle_curriculum.json).",
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[11, 22, 33], help="Seed list (default 11 22 33)."
    )
    parser.add_argument(
        "--max-stage", type=int, default=128, choices=[1, 8, 32, 128, 400],
        help="Highest curriculum horizon to include (default 128; 400 only with explicit intent).",
    )
    parser.add_argument(
        "--budget-scale", type=float, default=1.0,
        help="Multiplier applied to every stage's timestep/interval budget (default 1.0).",
    )
    parser.add_argument("--resume", action="store_true", help="Resume every seed already present.")
    parser.add_argument("--device", default=None, choices=["cpu", "cuda", "auto"])
    parser.add_argument("--n-envs", type=int, default=None)
    parser.add_argument("--verbose", type=int, default=0)
    parser.add_argument(
        "--allow-long-training", action="store_true",
        help="Explicit opt-in to run beyond the local dry-run envelope (Kaggle passes this).",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Validate config/curriculum assembly and the dataset/output for every seed, then stop.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        _screen_dataset_root(args.dataset_root)
        if not args.dataset_root.is_dir():
            raise SRPDIKError(f"--dataset-root is not a directory: {args.dataset_root}")
        if not args.config.is_file():
            raise SRPDIKError(f"--config not found: {args.config}")
        if not args.curriculum.is_file():
            raise SRPDIKError(f"--curriculum not found: {args.curriculum}")

        from srpdik.training.multiseed import (
            assert_local_training_budget_safe,
            resolved_budget_summary,
            run_multiseed,
        )

        budget = resolved_budget_summary(
            args.curriculum, max_stage=args.max_stage, budget_scale=args.budget_scale
        )
        per_seed_timesteps = int(budget["total_timesteps"])
        num_seeds = len(args.seeds)
        print(f"config:        {args.config}")
        print(f"curriculum:    {args.curriculum} -> stages {budget['stage_ids']}")
        print(f"seeds:         {args.seeds} ({num_seeds} seed(s))")
        print(f"max_stage:     {args.max_stage}")
        print(f"budget_scale:  {args.budget_scale}")
        print(f"timesteps:     {per_seed_timesteps} per seed, {per_seed_timesteps * num_seeds} total")
        print(
            "expected duration: not measured here -- run "
            "`python -m srpdik.cli.train_multiseed --dry-run` first, or read "
            "docs/KAGGLE_DRY_RUN_REPORT.md for a measured steps/s baseline"
        )

        assert_local_training_budget_safe(
            total_timesteps=per_seed_timesteps,
            num_seeds=num_seeds,
            max_horizon=args.max_stage,
            allow_long_training=args.allow_long_training or args.dry_run,
        )

        if args.dry_run:
            # A dry run still exercises real assembly for every seed (config resolution, dataset
            # open, model creation) via Trainer.prepare(), it just never calls Trainer.run().
            from srpdik.training.config import load_training_config
            from srpdik.training.multiseed import (
                build_seed_run_config_payload,
                seed_output_dir,
            )
            from srpdik.training.trainer import Trainer
            from srpdik.utils.json_io import dump_json

            args.output_root.mkdir(parents=True, exist_ok=True)
            for seed in args.seeds:
                output_dir = seed_output_dir(args.output_root, seed)
                payload = build_seed_run_config_payload(
                    args.config, args.curriculum, seed=seed,
                    max_stage=args.max_stage, budget_scale=args.budget_scale,
                )
                configs_dir = output_dir / "configs"
                configs_dir.mkdir(parents=True, exist_ok=True)
                seed_config_path = configs_dir / "seed_config.json"
                dump_json(seed_config_path, payload)
                config = load_training_config(
                    seed_config_path,
                    overrides={"seed": seed, "device": args.device, "n_envs": args.n_envs},
                )
                trainer = Trainer(
                    args.dataset_root, config, output_dir,
                    command=["python", "-m", "srpdik.cli.train_multiseed", "--dry-run"],
                    overwrite=True, verbose=args.verbose,
                )
                trainer.prepare()
                trainer.close()
                print(f"dry-run seed {seed}: assembled OK under {output_dir}")
            return EXIT_OK

        summary = run_multiseed(
            dataset_root=args.dataset_root,
            locked_config_path=args.config,
            curriculum_path=args.curriculum,
            output_root=args.output_root,
            seeds=args.seeds,
            max_stage=args.max_stage,
            budget_scale=args.budget_scale,
            resume=args.resume,
            device=args.device,
            n_envs=args.n_envs,
            verbose=args.verbose,
        )
    except SRPDIKError as exc:
        print(f"[REFUSED] {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_REFUSED

    for result in summary["results"]:
        print(
            f"seed {result['seed']}: ok={result['ok']} "
            f"timesteps={result['total_timesteps']} elapsed={result['elapsed_s']:.1f}s "
            f"curriculum={result['curriculum_summary'].get('status')}"
        )
        for violation in result["violations"]:
            print(f"[FAIL] seed {result['seed']}: {violation}", file=sys.stderr)

    return EXIT_OK if summary["all_ok"] else EXIT_RUN_FAILED


if __name__ == "__main__":
    raise SystemExit(main())
