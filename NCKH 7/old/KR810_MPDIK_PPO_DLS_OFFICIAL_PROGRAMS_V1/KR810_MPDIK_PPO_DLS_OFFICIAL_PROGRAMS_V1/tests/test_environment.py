"""Integration tests for the SR-PPO-DLS Gymnasium environment."""

import numpy as np
import pytest

from srpdik.constants import (
    ACTION_DIM,
    MODE_INITIALIZATION,
    MODE_TRACKING,
    OBSERVATION_DIM,
)
from srpdik.dls.solver import DLSFailureReason
from srpdik.envs import SRPPODLSEnv
from srpdik.exceptions import SplitAccessDenied
from srpdik.policy.safety_filter import SafetyReason

ZERO = np.zeros(ACTION_DIM, dtype=np.float32)


@pytest.fixture
def smoke_env(dataset_root):
    env = SRPPODLSEnv(dataset_root, config_name="smoke_env.json")
    yield env
    env.close()


@pytest.fixture(scope="module")
def horizon8_env(dataset_root):
    """A horizon-8 environment, built once because each step runs real DLS solves."""
    env = SRPPODLSEnv(dataset_root, config_name="base.json")
    yield env
    env.close()


# ---- spaces ------------------------------------------------------------------------


def test_spaces_match_the_locked_contract(smoke_env):
    assert smoke_env.observation_space.shape == (OBSERVATION_DIM,)
    assert smoke_env.observation_space.dtype == np.float32
    assert smoke_env.action_space.shape == (ACTION_DIM,)
    assert smoke_env.action_space.dtype == np.float32
    assert np.all(smoke_env.action_space.low == -1.0)
    assert np.all(smoke_env.action_space.high == 1.0)


# ---- reset -------------------------------------------------------------------------


def test_reset_returns_a_valid_observation_and_task_identity(smoke_env):
    observation, info = smoke_env.reset(seed=0)
    assert observation.shape == (OBSERVATION_DIM,)
    assert observation.dtype == np.float32
    assert np.all(np.isfinite(observation))

    episode = info["episode"]
    for key in ("trial_id", "trajectory_id", "difficulty", "start_waypoint", "horizon",
                "is_true_trial_start", "reset_strategy", "burn_in_waypoints"):
        assert key in episode
    assert episode["split"] == "development"
    assert info["observation_schema_version"] == "62d-v1.0.0"
    assert set(info["config_hashes"]) == {"observation", "action", "safety", "reward", "dls"}


def test_reset_is_deterministic_under_the_same_seed(smoke_env):
    first_observation, first_info = smoke_env.reset(seed=123)
    second_observation, second_info = smoke_env.reset(seed=123)
    np.testing.assert_array_equal(first_observation, second_observation)
    assert first_info["episode"]["trial_id"] == second_info["episode"]["trial_id"]

    _, other_info = smoke_env.reset(seed=124)
    assert isinstance(other_info["episode"]["trial_id"], str)


def test_reset_honours_an_explicitly_requested_trial(smoke_env):
    trial_id = smoke_env.dataset.trial_ids()[5]
    _, info = smoke_env.reset(seed=0, options={"trial_id": trial_id})
    assert info["episode"]["trial_id"] == trial_id


def test_initialization_episode_starts_at_waypoint_zero(smoke_env):
    _, info = smoke_env.reset(seed=1, options={"episode_kind": "initialization"})
    assert info["episode"]["start_waypoint"] == 0
    assert info["episode"]["is_true_trial_start"] is True
    assert info["mode"] == MODE_INITIALIZATION


def test_tracking_window_starts_mid_trajectory_in_tracking_mode(smoke_env):
    _, info = smoke_env.reset(seed=2, options={"episode_kind": "tracking"})
    assert info["episode"]["start_waypoint"] >= 1
    assert info["episode"]["is_true_trial_start"] is False
    # Design section 7.3: a window starting mid-trajectory is tracking, not initialization.
    assert info["mode"] == MODE_TRACKING
    assert info["episode"]["burn_in_ok"] is True
    assert info["episode"]["reset_strategy"] == "locked_dls_prefix_burn_in"


def test_history_is_zero_at_a_true_trial_start(smoke_env):
    observation, _ = smoke_env.reset(seed=3, options={"episode_kind": "initialization"})
    assert np.all(observation[36:50] == 0.0)  # previous delta + acceleration
    assert observation[57] == 0.0  # previous success
    assert observation[61] == 1.0  # is_trial_start


def test_no_history_leaks_across_episodes(smoke_env):
    """A fresh reset must not inherit the previous episode's motion history."""
    smoke_env.reset(seed=4, options={"episode_kind": "initialization"})
    smoke_env.step(np.full(ACTION_DIM, 0.05, dtype=np.float32))
    assert smoke_env._history.steps_recorded > 0

    observation, _ = smoke_env.reset(seed=5, options={"episode_kind": "initialization"})
    assert smoke_env._history.steps_recorded == 0
    assert smoke_env._history.q_previous is None
    assert np.all(observation[36:50] == 0.0)
    assert observation[57] == 0.0
    assert observation[58] == 0.0


# ---- step ---------------------------------------------------------------------------


def test_single_step_returns_the_gymnasium_five_tuple(smoke_env):
    smoke_env.reset(seed=6)
    observation, reward, terminated, truncated, info = smoke_env.step(ZERO)
    assert observation.shape == (OBSERVATION_DIM,)
    assert np.all(np.isfinite(observation))
    assert isinstance(reward, float) and np.isfinite(reward)
    assert isinstance(terminated, bool) and isinstance(truncated, bool)
    assert not truncated


def test_step_info_carries_the_full_paired_record(smoke_env):
    smoke_env.reset(seed=7)
    _, _, _, _, info = smoke_env.step(np.full(ACTION_DIM, 0.02, dtype=np.float32))
    assert info["safety"]["reason"] in SafetyReason.ALL
    assert set(info["task_key"]) >= {"trajectory_id", "trial_id", "waypoint_id", "dls_config_hash"}
    for arm in ("hybrid", "baseline"):
        assert {"success", "standard_success", "iterations", "position_error_m"} <= set(info[arm])
    assert "components" in info["reward"] and "flags" in info["reward"]


def test_one_step_environment_terminates_at_horizon_one(dataset_root):
    env = SRPPODLSEnv(dataset_root, config_name="smoke_env.json")
    env.reset(seed=8, options={"horizon": 1, "episode_kind": "initialization"})
    _, reward, terminated, truncated, _ = env.step(ZERO)
    assert terminated is True
    assert truncated is False
    assert np.isfinite(reward)
    env.close()


def test_horizon_8_episode_runs_to_completion(horizon8_env):
    _, info = horizon8_env.reset(seed=9, options={"horizon": 8, "episode_kind": "initialization"})
    assert info["episode"]["horizon"] == 8

    rewards = []
    modes = []
    terminated = truncated = False
    steps = 0
    while not (terminated or truncated) and steps < 8:
        observation, reward, terminated, truncated, info = horizon8_env.step(ZERO)
        assert np.all(np.isfinite(observation))
        assert np.isfinite(reward)
        rewards.append(reward)
        modes.append(info["mode"])
        steps += 1

    assert steps == 8
    assert terminated is True
    assert truncated is False
    # Exactly one initialization step, the rest tracking (design section 13.2).
    assert modes[0] == MODE_INITIALIZATION
    assert all(mode == MODE_TRACKING for mode in modes[1:])


def test_tracking_window_rollout_runs_entirely_in_tracking_mode(horizon8_env):
    """The burn-in path: a mid-trajectory window is valid state and every step is tracking."""
    _, info = horizon8_env.reset(
        seed=90, options={"horizon": 4, "episode_kind": "tracking", "start_waypoint": 6}
    )
    assert info["episode"]["start_waypoint"] == 6
    assert info["episode"]["burn_in_ok"] is True
    assert info["episode"]["is_true_trial_start"] is False

    indices = []
    terminated = False
    for _ in range(4):
        observation, reward, terminated, truncated, info = horizon8_env.step(ZERO)
        assert np.all(np.isfinite(observation))
        assert np.isfinite(reward)
        assert truncated is False
        assert info["mode"] == MODE_TRACKING
        indices.append(info["waypoint_index"])
        if terminated:
            break

    assert indices == [6, 7, 8, 9]
    assert terminated is True


def test_burn_in_reads_no_protected_reference(horizon8_env):
    """The window start comes from locked pure DLS, not from a dataset q_reference."""
    horizon8_env.reset(
        seed=91, options={"horizon": 2, "episode_kind": "tracking", "start_waypoint": 3}
    )
    targets = horizon8_env._targets
    assert not hasattr(targets, "q_reference")
    assert set(vars(targets)) == {
        "trajectory_id",
        "split",
        "waypoint_ids",
        "target_positions",
        "target_quaternions_wxyz",
        "content_hash",
    }
    # The burn-in advanced the chain away from q_initial using solver output only.
    assert horizon8_env._hybrid_chain.waypoints_processed == 3


def test_waypoint_index_advances_by_one_per_step(horizon8_env):
    horizon8_env.reset(seed=10, options={"horizon": 4, "episode_kind": "initialization"})
    seen = []
    for _ in range(4):
        _, _, terminated, _, info = horizon8_env.step(ZERO)
        seen.append(info["waypoint_index"])
        if terminated:
            break
    assert seen == list(range(len(seen)))


def test_ordinary_dls_failure_continues_the_episode_and_stays_finite(horizon8_env):
    """Design section 12.3: stagnation/max_iterations are recorded, not truncated."""
    horizon8_env.reset(seed=11, options={"horizon": 8, "episode_kind": "initialization"})
    ordinary_failures = 0
    for _ in range(8):
        observation, reward, terminated, truncated, info = horizon8_env.step(ZERO)
        assert np.all(np.isfinite(observation))
        assert np.isfinite(reward)
        assert truncated is False, "an ordinary DLS failure must never truncate"
        reason = info["hybrid"]["failure_reason"]
        if reason is not None:
            assert reason in DLSFailureReason.ALL
            if reason in DLSFailureReason.ORDINARY:
                ordinary_failures += 1
                assert terminated is False or info["waypoint_index"] == 7
        if terminated:
            break
    assert ordinary_failures >= 0  # the point is that none of them truncated


def test_zero_action_step_reproduces_the_pure_dls_baseline(horizon8_env):
    """The pipeline-identity check: with a == 0 the hybrid arm IS pure warm-start DLS."""
    horizon8_env.reset(seed=12, options={"horizon": 4, "episode_kind": "initialization"})
    for _ in range(4):
        _, _, terminated, _, info = horizon8_env.step(ZERO)
        assert info["safety"]["seed_displacement"] == 0.0
        hybrid, baseline = info["hybrid"], info["baseline"]
        assert hybrid["iterations"] == baseline["iterations"]
        assert hybrid["success"] == baseline["success"]
        assert hybrid["position_error_m"] == pytest.approx(baseline["position_error_m"], abs=1e-12)
        assert info["reward"]["flags"]["rescue"] is False
        assert info["reward"]["flags"]["degradation"] is False
        if terminated:
            break


def test_step_before_reset_is_an_error(dataset_root):
    from srpdik.exceptions import EnvironmentError_

    env = SRPPODLSEnv(dataset_root, config_name="smoke_env.json")
    with pytest.raises(EnvironmentError_, match="before reset"):
        env.step(ZERO)
    env.close()


def test_environment_refuses_a_frozen_split(dataset_root, tmp_path):
    import json

    from srpdik.config import load_env_config
    from srpdik.paths import config_path

    payload = json.loads(config_path("smoke_env.json").read_text(encoding="utf-8"))
    payload["environment"]["split"] = "frozen_test"
    bad = tmp_path / "frozen_env.json"
    bad.write_text(json.dumps(payload), encoding="utf-8")

    # Component paths resolve next to the config, so point them back at the real configs dir.
    payload["components"] = {
        key: str(config_path(name)) for key, name in payload["components"].items()
    }
    bad.write_text(json.dumps(payload), encoding="utf-8")

    config = load_env_config(bad)
    with pytest.raises(SplitAccessDenied):
        SRPPODLSEnv(dataset_root, config=config)
