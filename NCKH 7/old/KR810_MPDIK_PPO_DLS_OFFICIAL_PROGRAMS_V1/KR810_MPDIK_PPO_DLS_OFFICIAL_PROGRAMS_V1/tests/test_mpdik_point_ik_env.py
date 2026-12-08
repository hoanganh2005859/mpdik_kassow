"""MPDIKPointIKEnv: Point-IK primary training mode (prompt section 9.1)."""

import numpy as np
import pytest

from srpdik.envs.mpdik_ppo_dls_env import MPDIKPointIKEnv
from srpdik.mpdik_config import load_mpdik_full_config
from srpdik.mpdik_constants import ACTION_DIM, OBSERVATION_DIM


@pytest.fixture
def mpdik_config():
    return load_mpdik_full_config()


@pytest.fixture
def point_ik_env(dataset_root, mpdik_config, model_context):
    env = MPDIKPointIKEnv(dataset_root, config=mpdik_config, model_context=model_context)
    yield env
    env.close()


def test_spaces_are_locked(point_ik_env):
    assert tuple(point_ik_env.observation_space.shape) == (OBSERVATION_DIM,)
    assert tuple(point_ik_env.action_space.shape) == (ACTION_DIM,)
    assert np.allclose(point_ik_env.action_space.low, -1.0)
    assert np.allclose(point_ik_env.action_space.high, 1.0)


def test_reset_returns_valid_observation_with_initial_flag_set(point_ik_env):
    observation, info = point_ik_env.reset(seed=7)
    assert observation.shape == (OBSERVATION_DIM,)
    assert observation.dtype == np.float32
    assert np.all(np.isfinite(observation))
    assert observation[17] == 1.0
    assert "sample_id" in info


def test_reset_previous_action_is_zero(point_ik_env):
    observation, _info = point_ik_env.reset(seed=7)
    np.testing.assert_allclose(observation[7:14], np.zeros(7))


def test_step_after_reset_clears_initial_flag(point_ik_env):
    point_ik_env.reset(seed=7)
    observation, reward, terminated, truncated, info = point_ik_env.step(np.zeros(7))
    assert observation[17] == 0.0
    assert info["is_initial_state"] is True  # this step *was* the first decision
    assert np.isfinite(reward)


def test_second_step_is_not_initial(point_ik_env):
    point_ik_env.reset(seed=7)
    point_ik_env.step(np.zeros(7))
    observation, reward, terminated, truncated, info = point_ik_env.step(np.zeros(7))
    assert observation[17] == 0.0
    assert info["is_initial_state"] is False


def test_explicit_sample_selection_is_deterministic(point_ik_env):
    sample_ids = point_ik_env.dataset.sample_ids()
    observation1, info1 = point_ik_env.reset(seed=1, options={"sample_id": sample_ids[0]})
    observation2, info2 = point_ik_env.reset(seed=99, options={"sample_id": sample_ids[0]})
    assert info1["sample_id"] == info2["sample_id"] == sample_ids[0]
    np.testing.assert_allclose(observation1, observation2)


def test_deterministic_reset_and_step_under_same_seed_and_action(point_ik_env, mpdik_config, model_context, dataset_root):
    env_a = MPDIKPointIKEnv(dataset_root, config=mpdik_config, model_context=model_context)
    env_b = MPDIKPointIKEnv(dataset_root, config=mpdik_config, model_context=model_context)
    obs_a, info_a = env_a.reset(seed=123)
    obs_b, info_b = env_b.reset(seed=123)
    assert info_a["sample_id"] == info_b["sample_id"]
    np.testing.assert_allclose(obs_a, obs_b)

    action = np.array([0.1, -0.1, 0.2, -0.2, 0.3, -0.3, 0.0])
    obs_a2, r_a, t_a, tr_a, info_a2 = env_a.step(action)
    obs_b2, r_b, t_b, tr_b, info_b2 = env_b.step(action)
    np.testing.assert_allclose(obs_a2, obs_b2)
    assert r_a == pytest.approx(r_b)
    assert t_a == t_b
    env_a.close()
    env_b.close()


def test_step_before_reset_raises(mpdik_config, model_context, dataset_root):
    from srpdik.exceptions import EnvironmentError_

    env = MPDIKPointIKEnv(dataset_root, config=mpdik_config, model_context=model_context)
    with pytest.raises(EnvironmentError_):
        env.step(np.zeros(7))


def test_non_finite_action_truncates_without_crashing(point_ik_env):
    point_ik_env.reset(seed=7)
    action = np.zeros(7)
    action[0] = np.nan
    observation, reward, terminated, truncated, info = point_ik_env.step(action)
    assert truncated is True
    assert terminated is False
    assert reward == 0.0
    assert info.get("fatal") is True
    assert np.all(np.isfinite(observation))


def test_frozen_test_split_is_always_refused(dataset_root, mpdik_config, model_context):
    from srpdik.exceptions import SplitAccessDenied
    from srpdik.mpdik_config import MPDIKEnvConfig, MPDIKFullConfig

    frozen_env_cfg = MPDIKEnvConfig(
        task_mode="point_ik", split="frozen_test", training_mode=False,
        trajectory_horizon=mpdik_config.environment.trajectory_horizon,
        recovery_policy=mpdik_config.environment.recovery_policy,
        config_hash=mpdik_config.environment.config_hash,
    )
    frozen_config = MPDIKFullConfig(
        observation=mpdik_config.observation, action=mpdik_config.action, reward=mpdik_config.reward,
        environment=frozen_env_cfg, ppo=mpdik_config.ppo, component_hashes=mpdik_config.component_hashes,
    )
    with pytest.raises(SplitAccessDenied):
        MPDIKPointIKEnv(dataset_root, config=frozen_config, model_context=model_context)


def test_validation_split_requires_explicit_authorization(dataset_root, mpdik_config, model_context):
    from srpdik.exceptions import SplitAccessDenied
    from srpdik.mpdik_config import MPDIKEnvConfig, MPDIKFullConfig

    validation_env_cfg = MPDIKEnvConfig(
        task_mode="point_ik", split="validation", training_mode=False,
        trajectory_horizon=mpdik_config.environment.trajectory_horizon,
        recovery_policy=mpdik_config.environment.recovery_policy,
        config_hash=mpdik_config.environment.config_hash,
    )
    validation_config = MPDIKFullConfig(
        observation=mpdik_config.observation, action=mpdik_config.action, reward=mpdik_config.reward,
        environment=validation_env_cfg, ppo=mpdik_config.ppo, component_hashes=mpdik_config.component_hashes,
    )
    with pytest.raises(SplitAccessDenied):
        MPDIKPointIKEnv(dataset_root, config=validation_config, model_context=model_context, validation_authorized=False)

    # Explicit authorization is required and sufficient.
    env = MPDIKPointIKEnv(
        dataset_root, config=validation_config, model_context=model_context, validation_authorized=True
    )
    assert env.dataset.split == "validation"
    env.close()


def test_episode_terminates_within_step_budget(point_ik_env):
    """A short-budget config must terminate (via timeout) inside a bounded number of steps."""
    max_steps = 5
    observation, info = point_ik_env.reset(seed=3)
    # Force a tiny budget by mutating the resolved config value used at call time (frozen
    # dataclass -- bypassed deliberately, only for this test's isolated env instance).
    object.__setattr__(point_ik_env.config.reward, "max_mpdik_steps_per_target", max_steps)

    terminated = truncated = False
    steps = 0
    while not (terminated or truncated) and steps < max_steps + 2:
        observation, reward, terminated, truncated, info = point_ik_env.step(np.array([0.9, -0.9, 0.9, -0.9, 0.9, -0.9, 0.9]))
        steps += 1
    assert terminated or truncated
    assert steps <= max_steps + 1
