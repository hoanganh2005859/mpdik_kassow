"""``is_initial_state`` semantics (prompt section 2): 1.0 only at the first policy decision of a
true task/trial start; 0.0 everywhere else, including every subsequent MPDIK cycle, every later
waypoint, and every step of a tracking window that starts mid-trajectory."""

import numpy as np
import pytest

from srpdik.envs.mpdik_ppo_dls_env import MPDIKPointIKEnv, MPDIKTrajectoryEnv
from srpdik.mpdik_config import MPDIKEnvConfig, MPDIKFullConfig, load_mpdik_full_config


@pytest.fixture
def base_config():
    return load_mpdik_full_config()


def _short_trajectory_config(base_config, horizon=3):
    env_cfg = MPDIKEnvConfig(
        task_mode="trajectory",
        split=base_config.environment.split,
        training_mode=base_config.environment.training_mode,
        trajectory_horizon=horizon,
        recovery_policy=base_config.environment.recovery_policy,
        config_hash=base_config.environment.config_hash,
    )
    return MPDIKFullConfig(
        observation=base_config.observation, action=base_config.action, reward=base_config.reward,
        environment=env_cfg, ppo=base_config.ppo, component_hashes=base_config.component_hashes,
    )


def test_point_ik_flag_is_one_only_on_first_decision(dataset_root, base_config, model_context):
    env = MPDIKPointIKEnv(dataset_root, config=base_config, model_context=model_context)
    observation, _info = env.reset(seed=1)
    assert observation[17] == 1.0

    for _ in range(3):
        observation, _r, terminated, truncated, info = env.step(np.zeros(7))
        assert observation[17] == 0.0
        assert info["is_initial_state"] in (True, False)
        if terminated or truncated:
            break
    env.close()


def test_trajectory_true_start_flag_is_one_only_at_first_decision(dataset_root, base_config, model_context):
    config = _short_trajectory_config(base_config)
    env = MPDIKTrajectoryEnv(dataset_root, config=config, model_context=model_context)
    observation, info = env.reset(seed=2, options={"start_waypoint": 0})
    assert info["is_true_trial_start"] is True
    assert observation[17] == 1.0  # pre-decision observation still marks the state as initial

    seen_true = 0
    terminated = truncated = False
    steps = 0
    while not (terminated or truncated) and steps < 30:
        observation, _r, terminated, truncated, step_info = env.step(np.array([0.001] * 7))
        if step_info["is_initial_state"]:
            seen_true += 1
        assert observation[17] == 0.0  # the *next* observation is never initial
        steps += 1
    assert seen_true == 1  # exactly the first PPO decision of the whole episode
    env.close()


def test_trajectory_mid_window_start_is_never_initial(dataset_root, base_config, model_context):
    config = _short_trajectory_config(base_config)
    env = MPDIKTrajectoryEnv(dataset_root, config=config, model_context=model_context)
    observation, info = env.reset(seed=2, options={"start_waypoint": 5})
    assert info["is_true_trial_start"] is False
    assert observation[17] == 0.0

    terminated = truncated = False
    steps = 0
    while not (terminated or truncated) and steps < 30:
        observation, _r, terminated, truncated, step_info = env.step(np.array([0.001] * 7))
        assert step_info["is_initial_state"] is False
        assert observation[17] == 0.0
        steps += 1
    env.close()


def test_flag_stays_zero_across_waypoint_transitions(dataset_root, base_config, model_context):
    """Even after a waypoint completes/times out and advances, is_initial_state stays 0."""
    config = _short_trajectory_config(base_config, horizon=3)
    env = MPDIKTrajectoryEnv(dataset_root, config=config, model_context=model_context)
    object.__setattr__(env.config.reward, "max_mpdik_steps_per_target", 1)
    env.reset(seed=2, options={"start_waypoint": 0})

    terminated = truncated = False
    steps = 0
    waypoints_seen = set()
    while not (terminated or truncated) and steps < 10:
        observation, _r, terminated, truncated, info = env.step(np.array([0.001] * 7))
        waypoints_seen.add(info["current_waypoint"])
        if steps > 0:  # only the very first cycle of the episode may be initial
            assert info["is_initial_state"] is False
        assert observation[17] == 0.0
        steps += 1
    assert len(waypoints_seen) >= 2  # confirms waypoints actually advanced during this test
    env.close()
