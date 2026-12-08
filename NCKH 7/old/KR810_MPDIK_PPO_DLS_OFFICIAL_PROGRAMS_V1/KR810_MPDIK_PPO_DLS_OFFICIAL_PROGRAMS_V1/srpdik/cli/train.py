"""SR-PPO-DLS training CLI.

    python -m srpdik.cli.train --config configs/ppo_smoke.json \
        --dataset-root <DATASET_ROOT> --output results/smoke --seed 42

Every override this CLI accepts is folded into the config *before* the run is assembled and the
result is written to ``<output>/configs/resolved_config.json``. That file, not the command line
and not the source config, is the authoritative record of what was trained -- so a run can be
reproduced without reconstructing which flags were passed.

Refusals, all before any training starts:

- ``frozen_test`` in any form: as a split, as a marker inside the dataset path, or as a config
  value. The split guard denies it, and this CLI screens the path string as well.
- a dataset root that exposes protected content (``q_reference`` and friends) -- the Phase-1
  validator rejects the working export on exactly that basis.
- an output directory that already holds run artifacts, unless ``--resume`` or ``--overwrite``.
- a rollout/minibatch shape that does not divide evenly, and any other config policy violation.
- a resume whose checkpoint, normalization statistics, observation schema, curriculum or dataset
  fingerprint do not match this run.

Exit codes: ``0`` success, ``1`` a run that completed but failed its own gate, ``2`` a refusal or
configuration error.
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from srpdik.constants import SPLIT_DEVELOPMENT, SPLIT_FROZEN_TEST
from srpdik.data.split_guard import assert_split_access_allowed
from srpdik.exceptions import SRPDIKError

EXIT_OK = 0
EXIT_RUN_FAILED = 1
EXIT_REFUSED = 2

_FROZEN_MARKERS = ("frozen_test", "frozen-test", "eval_frozen", "frozen_public")


def _screen_dataset_root(dataset_root: Path) -> None:
    """Refuse a frozen-marked path before the loader is even constructed."""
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
        prog="python -m srpdik.cli.train",
        description="Train the SR-PPO-DLS residual policy on the development split.",
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Training config (train-v1.0.0), e.g. configs/ppo_smoke.json.",
    )
    parser.add_argument(
        "--dataset-root", type=Path, required=True, help="Path to the Dataset v2 public release."
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Run directory for every artifact."
    )
    parser.add_argument("--seed", type=int, default=None, help="Override the run seed.")
    parser.add_argument(
        "--device", default=None, choices=["cpu", "cuda", "auto"], help="Override the torch device."
    )
    parser.add_argument(
        "--total-timesteps", type=int, default=None, help="Override the run's timestep budget."
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=None,
        help="Run only the curriculum stage with this horizon (1/8/32/128/400).",
    )
    parser.add_argument(
        "--trajectory-limit", type=int, default=None, help="Use only the first N trajectories."
    )
    parser.add_argument(
        "--trial-limit", type=int, default=None, help="Use only N trials, balanced by difficulty."
    )
    parser.add_argument("--n-envs", type=int, default=None, help="Override the number of envs.")
    parser.add_argument(
        "--resume", action="store_true", help="Continue the run already in --output."
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Resume from a specific checkpoint file or run directory.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow writing into an --output that already holds run artifacts.",
    )
    parser.add_argument("--verbose", type=int, default=0, help="SB3 verbosity (0/1/2).")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config, dataset and output, write resolved_config.json, then stop.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    command = ["python", "-m", "srpdik.cli.train"] + list(argv if argv is not None else sys.argv[1:])

    try:
        if args.resume and args.overwrite:
            raise SRPDIKError("--resume and --overwrite are mutually exclusive")
        _screen_dataset_root(args.dataset_root)
        if not args.dataset_root.is_dir():
            raise SRPDIKError(f"--dataset-root is not a directory: {args.dataset_root}")

        # Imported here so that --help and the refusal checks do not require torch/SB3.
        from srpdik.training.config import load_training_config
        from srpdik.training.trainer import Trainer

        config = load_training_config(
            args.config,
            overrides={
                "seed": args.seed,
                "device": args.device,
                "total_timesteps": args.total_timesteps,
                "horizon": args.horizon,
                "trajectory_limit": args.trajectory_limit,
                "trial_limit": args.trial_limit,
                "n_envs": args.n_envs,
            },
        )
        if config.split == SPLIT_FROZEN_TEST:
            raise SRPDIKError("frozen_test can never be a training split")

        trainer = Trainer(
            args.dataset_root,
            config,
            args.output,
            command=command,
            resume=args.resume,
            resume_from=args.resume_from,
            overwrite=args.overwrite,
            verbose=args.verbose,
        )
    except SRPDIKError as exc:
        print(f"[REFUSED] {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_REFUSED

    try:
        trainer.prepare()
        print(f"config:       {config.source_name} (hash {config.config_hash[:12]})")
        print(f"dataset root: {args.dataset_root}")
        print(f"output:       {trainer.directories.root}")
        print(
            f"curriculum:   {len(config.curriculum)} stage(s) "
            f"{[s.stage_id for s in config.curriculum.stages]}"
        )
        print(
            f"sampler pool: {trainer.samplers[0].pool_summary()}"
            if trainer.samplers
            else "sampler pool: (none)"
        )
        print(f"budget:       {config.total_timesteps} timesteps, seed {config.seed}\n")

        if args.dry_run:
            print("dry run: configuration validated, nothing trained")
            return EXIT_OK

        result = trainer.run()
    except SRPDIKError as exc:
        print(f"[REFUSED] {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    finally:
        try:
            trainer.close()
        except Exception:  # noqa: BLE001 - closing must never mask the real outcome
            pass

    print(
        f"\ntrained {result.total_timesteps} timesteps in {result.elapsed_s:.1f}s "
        f"({result.steps_per_second:.2f} env steps/s)"
    )
    print(f"curriculum:   {result.curriculum_summary}")
    print(f"final model:  {result.final_model_path}")
    if result.best_model_path:
        print(f"best model:   {result.best_model_path}")
    if result.normalization_dir:
        print(f"normalization:{result.normalization_dir}")
    if result.final_evaluation:
        evaluation = result.final_evaluation
        print(
            "final eval:   "
            f"standard_success={evaluation['standard_success_rate']:.3f} "
            f"degradation={evaluation['degradation_rate']:.3f} "
            f"rescue={evaluation['rescue_rate']:.3f} "
            f"fallback={evaluation['safety_fallback_rate']:.3f} "
            f"finite={evaluation['all_metrics_finite']}"
        )
    for note in result.notes:
        print(f"note:         {note}")
    for violation in result.violations:
        print(f"[FAIL]        {violation}", file=sys.stderr)

    return EXIT_OK if result.ok else EXIT_RUN_FAILED


if __name__ == "__main__":
    raise SystemExit(main())
