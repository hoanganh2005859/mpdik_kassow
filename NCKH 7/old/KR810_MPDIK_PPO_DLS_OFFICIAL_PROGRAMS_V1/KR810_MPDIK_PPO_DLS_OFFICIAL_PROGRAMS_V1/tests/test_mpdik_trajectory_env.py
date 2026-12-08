"""MPDIKTrajectoryEnv: trajectory tracking, waypoint advance, and warm-start recovery (9.2)."""

import numpy as np
import pytest

from srpdik.envs.mpdik_ppo_dls_env import MPDIKTrajectoryEnv
from srpdik.mpdik_config import MPDIKEnvConfig, MPDIKFullConfig, load_mpdik_full_config


@pytest.fixture
def trajectory_config():
    base = load_mpdik_full_config()
    env_cfg = MPDIKEnvConfig(
        task_mode="trajectory",
        split=base.environment.split,
        training_mode=base.environment.training_mode,
        trajectory_horizon=3,
        recovery_policy=base.environment.recovery_policy,
        config_hash=base.environment.config_hash,
    )
    return MPDIKFullConfig(
        observation=base.observation,
        action=base.action,
        reward=base.reward,
        environment=env_cfg,
        ppo=base.ppo,
        component_hashes=base.component_hashes,
    )


@pytest.fixture
def trajectory_env(dataset_root, trajectory_config, model_context):
    env = MPDIKTrajectoryEnv(dataset_root, config=trajectory_config, model_context=model_context)
    yield env
    env.close()


def test_reset_at_true_trial_start_sets_initial_flag(trajectory_env):
    observation, info = trajectory_env.reset(seed=5, options={"start_waypoint": 0})
    assert info["is_true_trial_start"] is True
    assert observation[17] == 1.0


def test_reset_mid_trajectory_window_is_never_initial(trajectory_env):
    observation, info = trajectory_env.reset(seed=5, options={"start_waypoint": 4})
    assert info["is_true_trial_start"] is False
    assert observation[17] == 0.0
    # No reference joint state is ever read -- q_current must be finite and within limits.
    assert np.all(np.isfinite(observation))


def test_mid_trajectory_first_step_also_reports_not_initial(trajectory_env):
    trajectory_env.reset(seed=5, options={"start_waypoint": 4})
    observation, reward, terminated, truncated, info = trajectory_env.step(np.zeros(7))
    assert info["is_initial_state"] is False
    assert observation[17] == 0.0


def test_true_start_first_step_is_initial_then_never_again(trajectory_env):
    trajectory_env.reset(seed=5, options={"start_waypoint": 0})
    _obs, _r, _t, _tr, info1 = trajectory_env.step(np.zeros(7))
    assert info1["is_initial_state"] is True
    _obs, _r, _t, _tr, info2 = trajectory_env.step(np.zeros(7))
    assert info2["is_initial_state"] is False


def test_waypoint_only_advances_on_success_or_timeout(trajectory_env):
    trajectory_env.reset(seed=5, options={"start_waypoint": 0})
    # A near-zero, unhelpful action is very unlikely to complete a waypoint in one cycle.
    _obs, _r, terminated, truncated, info = trajectory_env.step(np.array([0.001] * 7))
    if not (info["waypoint_completed"] or info["waypoint_failed"]):
        assert info["current_waypoint"] == 0


def test_previous_action_resets_to_zero_on_waypoint_advance(trajectory_env):
    """Force a 1-step timeout budget so the very first cycle advances the waypoint."""
    object.__setattr__(trajectory_env.config.reward, "max_mpdik_steps_per_target", 1)
    trajectory_env.reset(seed=5, options={"start_waypoint": 0})
    observation, reward, terminated, truncated, info = trajectory_env.step(np.array([0.001] * 7))
    assert info["waypoint_failed"] or info["waypoint_completed"]
    np.testing.assert_allclose(observation[7:14], np.zeros(7))


def test_mde_moe_reset_on_new_waypoint(trajectory_env):
    object.__setattr__(trajectory_env.config.reward, "max_mpdik_steps_per_target", 1)
    trajectory_env.reset(seed=5, options={"start_waypoint": 0})
    trajectory_env.step(np.array([0.001] * 7))
    assert trajectory_env._state.mde == 0.85
    assert trajectory_env._state.moe == 2.0
    assert trajectory_env._state.target_step == 0


def test_recovery_uses_warm_state_never_a_reference(trajectory_env):
    """On waypoint failure, the next base state is the last success or the trial's own q_initial
    -- never a dataset q_reference (which this env never even loads)."""
    object.__setattr__(trajectory_env.config.reward, "max_mpdik_steps_per_target", 1)
    _obs, info0 = trajectory_env.reset(seed=5, options={"start_waypoint": 0})
    trial_initial = trajectory_env._state.q_trial_initial.copy()
    observation, reward, terminated, truncated, info = trajectory_env.step(np.array([0.001] * 7))
    assert info["waypoint_failed"] is True
    # last_successful_q is None on the very first waypoint failure -> recovers to trial initial.
    np.testing.assert_allclose(trajectory_env._state.q_current, trial_initial)


def test_episode_terminates_after_horizon_waypoints(trajectory_env):
    object.__setattr__(trajectory_env.config.reward, "max_mpdik_steps_per_target", 1)
    trajectory_env.reset(seed=5, options={"start_waypoint": 0})
    terminated = truncated = False
    steps = 0
    while not (terminated or truncated) and steps < 20:
        _obs, _r, terminated, truncated, info = trajectory_env.step(np.array([0.001] * 7))
        steps += 1
    assert terminated is True
    # horizon=3 waypoints, each takes exactly 1 cycle with the forced 1-step budget.
    assert steps == 3


def test_deterministic_under_same_seed(dataset_root, trajectory_config, model_context):
    env_a = MPDIKTrajectoryEnv(dataset_root, config=trajectory_config, model_context=model_context)
    env_b = MPDIKTrajectoryEnv(dataset_root, config=trajectory_config, model_context=model_context)
    obs_a, info_a = env_a.reset(seed=42, options={"start_waypoint": 0})
    obs_b, info_b = env_b.reset(seed=42, options={"start_waypoint": 0})
    assert info_a["trial_id"] == info_b["trial_id"]
    np.testing.assert_allclose(obs_a, obs_b)
    env_a.close()
    env_b.close()
