"""Session-3 paired development evaluation CLI.

    python -m srpdik.cli.paired_eval \
        --dataset-root <DATASET_ROOT> \
        --model results/dev_candidate/training/models/final_model.zip \
        --normalization results/dev_candidate/training/normalization \
        --env-config base.json \
        --output results/dev_candidate/paired_eval \
        --num-episodes 20 --horizon 8 --seed 5555

Runs :class:`srpdik.training.paired_evaluation.PairedDevEvaluator` for zero_action,
deterministic_policy and stochastic_policy against one trained checkpoint on a fixed development
episode set, and writes ``paired_sample_results.csv``, ``action_distribution.csv``,
``safety_rejections.csv`` and ``aggregate_metrics.json`` under ``--output``.
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from srpdik.constants import SPLIT_DEVELOPMENT
from srpdik.data.split_guard import assert_split_access_allowed
from srpdik.exceptions import SRPDIKError

EXIT_OK = 0
EXIT_REFUSED = 2

_FROZEN_MARKERS = ("frozen_test", "frozen-test", "eval_frozen", "frozen_public")


def _screen_dataset_root(dataset_root: Path) -> None:
    text = str(dataset_root).lower()
    for marker in _FROZEN_MARKERS:
        if marker in text:
            raise SRPDIKError(f"refusing --dataset-root {dataset_root}: frozen marker {marker!r}")
    assert_split_access_allowed(SPLIT_DEVELOPMENT, path=dataset_root, training_mode=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m srpdik.cli.paired_eval",
        description="Paired development evaluation of a trained checkpoint against pure DLS.",
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True, help="SB3 PPO .zip checkpoint.")
    parser.add_argument(
        "--normalization", type=Path, default=None, help="Directory with the frozen normalizer."
    )
    parser.add_argument("--env-config", default="base.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-episodes", type=int, default=20)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--seed", type=int, default=5555)
    parser.add_argument("--initialization-episode-fraction", type=float, default=0.5)
    parser.add_argument("--trajectory-limit", type=int, default=None)
    parser.add_argument("--trial-limit", type=int, default=None)
    parser.add_argument("--max-burn-in-waypoints", type=int, default=4)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        _screen_dataset_root(args.dataset_root)
        if not args.dataset_root.is_dir():
            raise SRPDIKError(f"--dataset-root is not a directory: {args.dataset_root}")
        if not args.model.is_file():
            raise SRPDIKError(f"--model not found: {args.model}")

        from srpdik.config import load_env_config
        from srpdik.data.dataset_v2 import DatasetV2
        from srpdik.training.env_factory import build_dataset
        from srpdik.training.normalization import ObservationNormalizer
        from srpdik.training.ppo_factory import load_ppo
        from srpdik.training.paired_evaluation_report import (
            run_and_write_paired_evaluation,
        )

        dataset = build_dataset(args.dataset_root, SPLIT_DEVELOPMENT)
        env_config = load_env_config(args.env_config)
        model = load_ppo(args.model, env=None, device="cpu")

        normalizer = None
        if args.normalization is not None:
            normalizer = ObservationNormalizer.load(
                args.normalization,
                expected_dataset_fingerprint=dataset.manifest_fingerprint(),
                training=False,
            )

        result = run_and_write_paired_evaluation(
            dataset_root=args.dataset_root,
            env_config=env_config,
            dataset=dataset,
            model=model,
            normalizer=normalizer,
            output_dir=args.output,
            num_episodes=args.num_episodes,
            horizon=args.horizon,
            seed=args.seed,
            initialization_episode_fraction=args.initialization_episode_fraction,
            trajectory_limit=args.trajectory_limit,
            trial_limit=args.trial_limit,
            max_burn_in_waypoints=args.max_burn_in_waypoints,
        )
    except SRPDIKError as exc:
        print(f"[REFUSED] {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_REFUSED

    print(f"episodes: {result['num_episodes']}, total rows: {result['num_rows']}")
    print(f"zero-action identity: {result['zero_action_identity']}")
    for method, summary in result["aggregate"].items():
        print(
            f"{method}: success={summary.get('standard_success_rate'):.3f} "
            f"degradation={summary.get('degradation_rate'):.3f} "
            f"rescue={summary.get('rescue_rate'):.3f} "
            f"fallback={summary.get('safety_fallback_rate'):.3f} "
            f"saturation={summary.get('action_saturation_rate'):.3f}"
        )
    print(f"artifacts written under: {args.output}")
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
