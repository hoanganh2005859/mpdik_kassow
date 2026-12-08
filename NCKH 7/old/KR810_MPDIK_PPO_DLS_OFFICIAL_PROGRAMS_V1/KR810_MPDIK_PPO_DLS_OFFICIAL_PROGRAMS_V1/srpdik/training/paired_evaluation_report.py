"""Ties :mod:`paired_evaluation` and :mod:`action_diagnostics` into the session-3 artifact set.

One call, ``run_and_write_paired_evaluation``, produces every file
``docs/PAIRED_DEV_EVALUATION_REPORT.md`` describes:

- ``paired_sample_results.csv`` -- one row per (episode, method, waypoint step).
- ``action_distribution.csv`` -- one row per (method, joint).
- ``safety_rejections.csv`` -- one row per (method, rejection reason).
- ``aggregate_metrics.json`` -- per-method summary, split by mode and difficulty, plus the
  zero-action identity check.

Kept out of :mod:`paired_evaluation` itself so that module stays pure (in, rows out) and every I/O
side effect lives in one place.
"""

from pathlib import Path
from typing import Optional, Union

from srpdik.config import EnvConfig
from srpdik.data.dataset_v2 import DatasetV2
from srpdik.training.action_diagnostics import (
    learned_log_std,
    per_joint_statistics,
    safety_rejection_breakdown,
)
from srpdik.training.logging_io import CsvLog
from srpdik.training.normalization import ObservationNormalizer
from srpdik.training.paired_evaluation import (
    ALL_METHODS,
    METHOD_ZERO_ACTION,
    PAIRED_SAMPLE_COLUMNS,
    PairedDevEvaluator,
    aggregate_paired_results,
    verify_zero_action_identity,
)
from srpdik.utils.json_io import dump_json

ACTION_DISTRIBUTION_REPORT_COLUMNS = (
    "method",
    "joint_index",
    "mean_raw_action",
    "std_raw_action",
    "mean_bounded_action",
    "std_bounded_action",
    "learned_log_std",
    "learned_sigma",
    "fraction_abs_raw_gt_0_95",
    "fraction_clipped",
    "mean_residual_magnitude_rad",
    "std_residual_magnitude_rad",
    "mean_projection_shift_rad",
    "num_samples",
)

SAFETY_REJECTION_REPORT_COLUMNS = (
    "method",
    "reason",
    "count",
    "fraction_of_rejections",
    "fraction_of_all_steps",
    "mean_action_norm",
    "mean_projection_distance",
)


def run_and_write_paired_evaluation(
    *,
    dataset_root: Union[str, Path],
    env_config: EnvConfig,
    dataset: DatasetV2,
    model,
    normalizer: Optional[ObservationNormalizer],
    output_dir: Union[str, Path],
    num_episodes: int,
    horizon: int,
    seed: int,
    initialization_episode_fraction: float = 0.5,
    trajectory_limit: Optional[int] = None,
    trial_limit: Optional[int] = None,
    max_burn_in_waypoints: int = 4,
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    evaluator = PairedDevEvaluator(
        dataset_root,
        env_config,
        dataset,
        num_episodes=num_episodes,
        horizon=horizon,
        initialization_episode_fraction=initialization_episode_fraction,
        seed=seed,
        trajectory_limit=trajectory_limit,
        trial_limit=trial_limit,
        max_burn_in_waypoints=max_burn_in_waypoints,
        namespace="srpdik.training.paired_evaluation_report",
    )
    rows = evaluator.run(model=model, methods=ALL_METHODS, normalizer=normalizer)
    zero_action_identity = verify_zero_action_identity(rows)
    aggregate = aggregate_paired_results(rows)
    log_std = learned_log_std(model)

    sample_log = CsvLog(output_dir / "paired_sample_results.csv", PAIRED_SAMPLE_COLUMNS)
    for row in rows:
        sample_log.write({key: row.get(key) for key in PAIRED_SAMPLE_COLUMNS})

    distribution_log = CsvLog(
        output_dir / "action_distribution.csv", ACTION_DISTRIBUTION_REPORT_COLUMNS
    )
    rejection_log = CsvLog(output_dir / "safety_rejections.csv", SAFETY_REJECTION_REPORT_COLUMNS)

    for method in ALL_METHODS:
        method_rows = [row for row in rows if row["method"] == method]
        if not method_rows:
            continue
        joint_log_std = None if method == METHOD_ZERO_ACTION else log_std
        for joint_stats in per_joint_statistics(method_rows, learned_log_std=joint_log_std):
            distribution_log.write({"method": method, **joint_stats})
        for reason_stats in safety_rejection_breakdown(method_rows):
            rejection_log.write({"method": method, **reason_stats})

    dump_json(
        output_dir / "aggregate_metrics.json",
        {
            "num_episodes": evaluator.num_episodes,
            "num_rows": len(rows),
            "seed": seed,
            "horizon": horizon,
            "learned_log_std": log_std,
            "zero_action_identity": zero_action_identity,
            "aggregate": aggregate,
        },
    )

    return {
        "num_episodes": evaluator.num_episodes,
        "num_rows": len(rows),
        "zero_action_identity": zero_action_identity,
        "aggregate": aggregate,
    }
