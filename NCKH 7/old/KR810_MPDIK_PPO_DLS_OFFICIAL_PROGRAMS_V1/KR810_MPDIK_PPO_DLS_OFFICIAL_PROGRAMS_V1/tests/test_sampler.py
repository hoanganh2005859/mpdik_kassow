"""Training episode sampler: determinism, the two episode kinds, filters and split safety.

The sampler is the only component that decides which data a training run sees, so it is also the
last place a split leak could originate. Its determinism contract is stronger than "same seed,
same stream": episode *i* is a pure function of ``(seed, stage_id, i)``, which is what lets a
resumed run continue an interrupted stream exactly.
"""

import numpy as np
import pytest

from srpdik.constants import (
    MODE_INITIALIZATION,
    MODE_TRACKING,
    TRIAL_DIFFICULTIES,
    WAYPOINTS_PER_TRAJECTORY,
)
from srpdik.data.dataset_v2 import DatasetV2
from srpdik.exceptions import EnvironmentError_, SplitAccessDenied
from srpdik.training.sampler import (
    EPISODE_KIND_INITIALIZATION,
    EPISODE_KIND_TRACKING,
    EpisodeSampler,
)


@pytest.fixture(scope="module")
def development_dataset(request):
    root = request.getfixturevalue("dataset_root")
    return DatasetV2(root, split="development", training_mode=True)


def _sampler(dataset, **kwargs):
    defaults = dict(
        seed=42,
        initialization_episode_fraction=0.5,
        horizon=8,
        max_burn_in_waypoints=8,
        trajectory_limit=2,
        trial_limit=6,
    )
    defaults.update(kwargs)
    return EpisodeSampler(dataset, **defaults)


# ---------------------------------------------------------------------------------------
# determinism
# ---------------------------------------------------------------------------------------


def test_same_seed_produces_the_same_stream(development_dataset):
    a = _sampler(development_dataset)
    b = _sampler(development_dataset)
    assert [p.as_row() for p in a.plans(24)] == [p.as_row() for p in b.plans(24)]


def test_different_seeds_produce_different_streams(development_dataset):
    a = _sampler(development_dataset, seed=1)
    b = _sampler(development_dataset, seed=2)
    assert [p.trial_id for p in a.plans(24)] != [p.trial_id for p in b.plans(24)]


def test_plan_is_addressable_by_index_not_call_order(development_dataset):
    """Resuming at index k must draw what an uninterrupted run would have drawn at k."""
    sampler = _sampler(development_dataset)
    straight = sampler.plans(10)

    resumed = _sampler(development_dataset)
    resumed.set_cursor(7)
    assert resumed.next_plan().as_row() == straight[7].as_row()


def test_plan_does_not_consume_state(development_dataset):
    sampler = _sampler(development_dataset)
    assert sampler.plan(3).as_row() == sampler.plan(3).as_row()
    assert sampler.cursor == 0


def test_stage_id_changes_the_stream(development_dataset):
    sampler = _sampler(development_dataset)
    first = [p.trial_id for p in sampler.plans(16)]
    sampler.set_stage(stage_id="h8", horizon=8, initialization_episode_fraction=0.5)
    assert [p.trial_id for p in sampler.plans(16)] != first


# ---------------------------------------------------------------------------------------
# episode kinds
# ---------------------------------------------------------------------------------------


def test_initialization_episodes_start_at_waypoint_zero(development_dataset):
    sampler = _sampler(development_dataset, initialization_episode_fraction=1.0)
    for plan in sampler.plans(12):
        assert plan.episode_kind == EPISODE_KIND_INITIALIZATION
        assert plan.start_waypoint == 0
        assert plan.expected_mode == MODE_INITIALIZATION


def test_tracking_episodes_start_after_waypoint_zero(development_dataset):
    sampler = _sampler(development_dataset, initialization_episode_fraction=0.0)
    for plan in sampler.plans(12):
        assert plan.episode_kind == EPISODE_KIND_TRACKING
        assert plan.start_waypoint >= 1
        assert plan.expected_mode == MODE_TRACKING


def test_tracking_start_respects_the_burn_in_budget(development_dataset):
    sampler = _sampler(
        development_dataset, initialization_episode_fraction=0.0, max_burn_in_waypoints=3
    )
    for plan in sampler.plans(32):
        assert 1 <= plan.start_waypoint <= 3


def test_window_never_runs_past_the_trajectory(development_dataset):
    sampler = _sampler(
        development_dataset,
        initialization_episode_fraction=0.0,
        horizon=8,
        max_burn_in_waypoints=64,
    )
    for plan in sampler.plans(32):
        assert plan.start_waypoint + plan.horizon <= WAYPOINTS_PER_TRAJECTORY


def test_mix_follows_the_configured_fraction(development_dataset):
    """The ratio is a config value; nothing in the sampler hard-codes 30/70."""
    for fraction in (0.25, 0.5, 0.75):
        sampler = _sampler(development_dataset, initialization_episode_fraction=fraction)
        plans = sampler.plans(600)
        counts = sampler.mode_counts(plans)
        observed = counts[MODE_INITIALIZATION] / len(plans)
        assert abs(observed - fraction) < 0.06, (fraction, observed)


def test_horizon_comes_from_the_stage(development_dataset):
    sampler = _sampler(development_dataset, horizon=1)
    assert all(plan.horizon == 1 for plan in sampler.plans(8))
    sampler.set_stage(stage_id="h8", horizon=8, initialization_episode_fraction=0.5)
    assert all(plan.horizon == 8 for plan in sampler.plans(8))


# ---------------------------------------------------------------------------------------
# pool filters
# ---------------------------------------------------------------------------------------


def test_trajectory_limit_restricts_the_pool(development_dataset):
    sampler = _sampler(development_dataset, trajectory_limit=2, trial_limit=None)
    assert sampler.pool_summary()["num_trajectories"] == 2
    assert len({plan.trajectory_id for plan in sampler.plans(64)}) <= 2


def test_trial_limit_restricts_the_pool(development_dataset):
    sampler = _sampler(development_dataset, trajectory_limit=None, trial_limit=9)
    assert sampler.pool_size == 9


def test_trial_limit_stays_balanced_across_difficulties(development_dataset):
    sampler = _sampler(
        development_dataset, trajectory_limit=None, trial_limit=6, balance_difficulties=True
    )
    counts = sampler.pool_summary()["by_difficulty"]
    assert counts == {difficulty: 2 for difficulty in TRIAL_DIFFICULTIES}


def test_balanced_sampling_covers_every_difficulty(development_dataset):
    sampler = _sampler(development_dataset, balance_difficulties=True)
    seen = {plan.difficulty for plan in sampler.plans(30)}
    assert seen == set(TRIAL_DIFFICULTIES)


def test_pool_filters_are_reproducible(development_dataset):
    a = _sampler(development_dataset, trial_limit=6)
    b = _sampler(development_dataset, trial_limit=6)
    assert a.pool_summary() == b.pool_summary()


def test_empty_pool_is_refused(development_dataset):
    with pytest.raises(EnvironmentError_, match="pool is empty"):
        _sampler(development_dataset, trajectory_limit=1, trial_limit=0)


# ---------------------------------------------------------------------------------------
# split safety
# ---------------------------------------------------------------------------------------


def test_sampler_refuses_a_non_development_dataset(dataset_root):
    """Constructing the dataset itself is denied first -- the guard is fail-closed."""
    with pytest.raises(SplitAccessDenied):
        DatasetV2(dataset_root, split="frozen_test", training_mode=True)
    with pytest.raises(SplitAccessDenied):
        DatasetV2(dataset_root, split="validation", training_mode=True)


def test_plans_carry_only_identity_never_content(development_dataset):
    """A plan must not smuggle joint-space data out of the dataset."""
    row = _sampler(development_dataset).plan(0).as_row()
    for key, value in row.items():
        assert not isinstance(value, np.ndarray)
        assert "q_" not in key
        assert "reference" not in key


def test_episode_options_match_the_environment_contract(development_dataset):
    options = _sampler(development_dataset).plan(0).as_options()
    assert set(options) == {"trial_id", "episode_kind", "start_waypoint", "horizon"}
