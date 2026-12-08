"""Session-3 exploration-calibration sweep CLI.

    python -m srpdik.cli.sweep_log_std \
        --config configs/ppo_smoke.json \
        --dataset-root <DATASET_ROOT> \
        --output results/dev_candidate/sweep \
        --values -2.0 -1.5 -1.0 -0.5 0.0

Trains one short candidate per ``--values`` entry (identical base config, only
``policy.log_std_init`` differs), paired-evaluates each on a fixed development episode set, and
writes ``sweep_summary.csv`` + ``selected_candidate.json`` under ``--output``. See
``srpdik/training/exploration_sweep.py`` for what "identical" and "selected" mean.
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
        prog="python -m srpdik.cli.sweep_log_std",
        description="Sweep policy.log_std_init on a fixed development subset.",
    )
    parser.add_argument("--config", required=True, help="Base train-v1.0.0 config to override.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--values",
        type=float,
        nargs="+",
        default=[-2.0, -1.5, -1.0, -0.5, 0.0],
        help="log_std_init candidates (must include at least 3: small/medium/current).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--paired-eval-episodes", type=int, default=10)
    parser.add_argument("--paired-eval-horizon", type=int, default=4)
    parser.add_argument("--paired-eval-seed", type=int, default=9001)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if len(args.values) < 3:
            raise SRPDIKError("--values must include at least 3 candidates")
        _screen_dataset_root(args.dataset_root)
        if not args.dataset_root.is_dir():
            raise SRPDIKError(f"--dataset-root is not a directory: {args.dataset_root}")

        from srpdik.training.exploration_sweep import run_sweep, write_sweep_artifacts

        result = run_sweep(
            dataset_root=args.dataset_root,
            base_config_path=args.config,
            output_dir=args.output,
            log_std_values=args.values,
            seed=args.seed,
            paired_eval_episodes=args.paired_eval_episodes,
            paired_eval_horizon=args.paired_eval_horizon,
            paired_eval_seed=args.paired_eval_seed,
        )
        write_sweep_artifacts(args.output, result)
    except SRPDIKError as exc:
        print(f"[REFUSED] {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_REFUSED

    print(f"sweep candidates: {[c['candidate_id'] for c in result['candidates']]}")
    print(f"zero-action identity: {result['zero_action_identity']}")
    print(f"selected candidate: {result['selected_candidate_id']}")
    print(f"artifacts written under: {args.output}")
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
