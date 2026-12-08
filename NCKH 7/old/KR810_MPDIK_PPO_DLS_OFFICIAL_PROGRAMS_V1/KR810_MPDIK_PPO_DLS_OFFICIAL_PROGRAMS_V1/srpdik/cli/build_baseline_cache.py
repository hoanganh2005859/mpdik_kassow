"""Deterministic pure-DLS baseline cache builder.

    python -m srpdik.cli.build_baseline_cache --dataset-root PATH --output cache.json

Runs the locked solver over a warm-start chain for each requested trial and writes the paired
baseline rows. Because the locked solver is a pure function of (model, seed, target, config),
rebuilding always yields the same rows -- nothing is sampled.

The chain seeds come from each trial's own ``q_initial`` and the solver's own outputs. No
dataset ``q_reference`` is ever read.
"""

import argparse
import sys
from pathlib import Path

from srpdik.baseline.cache import BaselineCache
from srpdik.config import load_env_config
from srpdik.data.dataset_v2 import DatasetV2
from srpdik.envs.recovery import SequentialChain
from srpdik.kinematics.model_loader import load_model_context


def build_cache(
    dataset_root: Path,
    output: Path,
    *,
    config_name: str = "base.json",
    max_trials: int = 4,
    max_waypoints: int = 8,
    split: str = "development",
) -> dict:
    """Build and persist baseline rows. Returns a summary dict."""
    config = load_env_config(config_name)
    model_context = load_model_context()
    dataset = DatasetV2(dataset_root, split=split, training_mode=True)

    cache = BaselineCache(
        model_context=model_context,
        dls_config=config.dls,
        dls_config_hash=config.component_hashes["dls"],
        dataset_fingerprint=dataset.manifest_fingerprint(),
        split=dataset.split,
        success_tiers=config.success_tiers,
    )

    trials = dataset.trials()[:max_trials]
    standard_successes = 0
    rows = 0

    for trial in trials:
        targets = dataset.trajectory(trial.trajectory_id)
        chain = SequentialChain.start(trial.q_initial)
        waypoint_count = min(max_waypoints, targets.num_waypoints)

        for waypoint_id in range(waypoint_count):
            target_position, target_rotation = targets.target(waypoint_id)
            seed = chain.q_current.copy()
            key = cache.make_key(
                trajectory_id=trial.trajectory_id,
                trial_id=trial.trial_id,
                waypoint_id=waypoint_id,
                q_base=seed,
            )
            record = cache.solve(key, seed, target_position, target_rotation)
            chain.advance(record.as_result())
            rows += 1
            standard_successes += int(record.standard_success)

    cache.save(output)
    return {
        "output": str(output),
        "rows": rows,
        "trials": len(trials),
        "waypoints_per_trial": max_waypoints,
        "standard_success_rate": (standard_successes / rows) if rows else 0.0,
        "dataset_fingerprint": dataset.manifest_fingerprint(),
        "dls_config_hash": config.component_hashes["dls"],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m srpdik.cli.build_baseline_cache",
        description="Build a deterministic pure-DLS baseline cache for paired comparison.",
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", default="base.json")
    parser.add_argument("--max-trials", type=int, default=4)
    parser.add_argument("--max-waypoints", type=int, default=8)
    parser.add_argument("--split", default="development")
    args = parser.parse_args(argv)

    summary = build_cache(
        args.dataset_root,
        args.output,
        config_name=args.config,
        max_trials=args.max_trials,
        max_waypoints=args.max_waypoints,
        split=args.split,
    )
    for key, value in summary.items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
