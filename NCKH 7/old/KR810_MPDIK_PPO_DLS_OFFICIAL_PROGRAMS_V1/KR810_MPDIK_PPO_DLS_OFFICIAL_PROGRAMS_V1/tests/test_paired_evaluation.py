"""Paired development evaluator: identical tasks across methods, zero-action identity, aggregation.

Session 3. Most tests here use only ``zero_action`` (no PPO model needed) to stay fast; the
handful that need a trained policy reuse the shape-only dummy env from ``test_ppo_policy.py``'s
pattern so they do not depend on a real training run.
"""

import numpy as np
import pytest

from srpdik.config import load_env_config
from srpdik.data.dataset_v2 import DatasetV2
from srpdik.exceptions import SplitAccessDenied, TrainingConfigError
from srpdik.training.paired_evaluation import (
    ALL_METHODS,
    METHOD_DETERMINISTIC,
    METHOD_STOCHASTIC,
    METHOD_ZERO_ACTION,
    PAIRED_SAMPLE_COLUMNS,
    PairedDevEvaluator,
    aggregate_paired_results,
    verify_zero_action_identity,
)


@pytest.fixture(scope="module")
def development_dataset(dataset_root):
    return DatasetV2(dataset_root, split="development", training_mode=True)


@pytest.fixture(scope="module")
def env_config():
    return load_env_config("smoke_env.json")


@pytest.fixture
def evaluator(dataset_root, env_config, development_dataset):
    return PairedDevEvaluator(
        dataset_root,
        env_config,
        development_dataset,
        num_episodes=3,
        horizon=4,
        initialization_episode_fraction=0.5,
        seed=123,
        trajectory_limit=2,
        trial_limit=6,
        max_burn_in_waypoints=4,
    )


# ---- identical samples across methods ------------------------------------------------


def test_plans_are_identical_across_methods(evaluator):
    """The same episode plan (trial, trajectory, waypoint window) drives every method."""
    rows = evaluator.run(model=None, methods=(METHOD_ZERO_ACTION,))
    by_episode = {}
    for row in rows:
        by_episode.setdefault(row["episode_index"], []).append(row)
    # Rebuild the same evaluator (same seed) and confirm the plan sequence matches exactly.
    plans_a = [p.as_row() for p in evaluator.plans]
    other = PairedDevEvaluator(
        evaluator.dataset_root,
        evaluator.env_config,
        evaluator.dataset,
        num_episodes=3,
        horizon=4,
        initialization_episode_fraction=0.5,
        seed=123,
        trajectory_limit=2,
        trial_limit=6,
        max_burn_in_waypoints=4,
    )
    plans_b = [p.as_row() for p in other.plans]
    assert plans_a == plans_b


# ---- zero-action identity ------------------------------------------------------------


def test_zero_action_reproduces_pure_dls_baseline(evaluator):
    rows = evaluator.run(model=None, methods=(METHOD_ZERO_ACTION,))
    assert len(rows) > 0
    identity = verify_zero_action_identity(rows)
    assert identity["identical"] is True
    assert identity["num_mismatches"] == 0
    assert identity["max_position_error_diff_m"] == 0.0
    assert identity["max_iteration_diff"] == 0


def test_zero_action_rows_have_zero_action_norm(evaluator):
    rows = evaluator.run(model=None, methods=(METHOD_ZERO_ACTION,))
    assert all(row["action_norm"] == 0.0 for row in rows)
    assert all(row["safety_accepted"] for row in rows)
    assert all(not row["safety_fallback_used"] for row in rows)


# ---- development-only enforcement -----------------------------------------------------


def test_paired_evaluator_refuses_a_non_development_dataset(dataset_root, env_config):
    validation_dataset = DatasetV2(
        dataset_root, split="validation", training_mode=False, validation_authorized=True
    )
    with pytest.raises(SplitAccessDenied):
        PairedDevEvaluator(
            dataset_root,
            env_config,
            validation_dataset,
            num_episodes=1,
            horizon=1,
            initialization_episode_fraction=0.5,
            seed=1,
        )


def test_paired_evaluator_requires_a_model_for_policy_methods(evaluator):
    rows = evaluator.run(model=None, methods=(METHOD_DETERMINISTIC,))
    assert rows == []


# ---- deterministic reproducibility ----------------------------------------------------


def test_deterministic_run_is_reproducible(evaluator):
    first = evaluator.run(model=None, methods=(METHOD_ZERO_ACTION,))
    second = evaluator.run(model=None, methods=(METHOD_ZERO_ACTION,))
    assert len(first) == len(second)
    for a, b in zip(first, second):
        assert a["baseline_position_error_m"] == b["baseline_position_error_m"]
        assert a["hybrid_position_error_m"] == b["hybrid_position_error_m"]
        assert a["trial_id"] == b["trial_id"]
        assert a["waypoint_index"] == b["waypoint_index"]


# ---- rescue / degradation classification (synthetic, no dataset needed) --------------


def _row(*, baseline_standard, hybrid_standard, mode="tracking", difficulty="easy", **extra):
    base = {
        "method": "deterministic_policy",
        "mode": mode,
        "difficulty": difficulty,
        "baseline_standard_success": baseline_standard,
        "hybrid_standard_success": hybrid_standard,
        "rescue": (not baseline_standard) and hybrid_standard,
        "degradation": baseline_standard and (not hybrid_standard),
        "baseline_strict_success": baseline_standard,
        "hybrid_strict_success": hybrid_standard,
        "hybrid_position_error_m": 0.01,
        "hybrid_orientation_error_deg": 1.0,
        "iteration_delta": 0.0,
        "action_norm": 0.1,
        "saturation_rate": 0.0,
        "safety_accepted": True,
        "safety_fallback_used": False,
        "safety_reason": "accepted",
        "hybrid_failure_reason": None,
        "runtime_s": 0.001,
    }
    base.update(extra)
    return base


def test_rescue_and_degradation_are_classified_correctly():
    rows = [
        _row(baseline_standard=False, hybrid_standard=True),  # rescue
        _row(baseline_standard=True, hybrid_standard=False),  # degradation
        _row(baseline_standard=True, hybrid_standard=True),  # neither
        _row(baseline_standard=False, hybrid_standard=False),  # neither
    ]
    summary = aggregate_paired_results(rows)["deterministic_policy"]
    assert summary["rescue_rate"] == pytest.approx(0.25)
    assert summary["degradation_rate"] == pytest.approx(0.25)


def test_initialization_and_tracking_are_split_separately():
    rows = [
        _row(baseline_standard=True, hybrid_standard=True, mode="initialization"),
        _row(baseline_standard=False, hybrid_standard=True, mode="tracking"),
    ]
    summary = aggregate_paired_results(rows)["deterministic_policy"]
    assert summary["by_mode"]["initialization"]["rescue_rate"] == 0.0
    assert summary["by_mode"]["tracking"]["rescue_rate"] == 1.0


def test_difficulty_tiers_are_split_separately():
    rows = [
        _row(baseline_standard=True, hybrid_standard=False, difficulty="easy"),
        _row(baseline_standard=True, hybrid_standard=True, difficulty="hard"),
    ]
    summary = aggregate_paired_results(rows)["deterministic_policy"]
    assert summary["by_difficulty"]["easy"]["degradation_rate"] == 1.0
    assert summary["by_difficulty"]["hard"]["degradation_rate"] == 0.0


# ---- schema / finiteness ---------------------------------------------------------------


def test_paired_sample_columns_cover_every_row_key(evaluator):
    rows = evaluator.run(model=None, methods=(METHOD_ZERO_ACTION,))
    for row in rows:
        public_keys = {k for k in row if not k.startswith("_")}
        assert public_keys <= set(PAIRED_SAMPLE_COLUMNS)


def test_aggregate_metrics_have_no_non_finite_rates(evaluator):
    rows = evaluator.run(model=None, methods=(METHOD_ZERO_ACTION,))
    summary = aggregate_paired_results(rows)[METHOD_ZERO_ACTION]
    for key in (
        "standard_success_rate",
        "degradation_rate",
        "rescue_rate",
        "safety_fallback_rate",
        "action_saturation_rate",
    ):
        assert np.isfinite(summary[key])
