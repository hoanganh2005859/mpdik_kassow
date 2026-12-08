"""PPO actor-critic: construction, action contract, determinism, and the residual/safety path.

The last test in this file is the one that matters most for the method's claim: an actor action
does not go to the solver. It is mapped to a bounded residual, gated by the safety filter, and
only the *accepted* seed reaches the full locked DLS solve -- and a zero action reproduces pure
warm-start DLS exactly.
"""

import numpy as np
import pytest

from srpdik.constants import ACTION_DIM, OBSERVATION_DIM

pytest.importorskip("torch", reason="PPO tests require torch")
pytest.importorskip("stable_baselines3", reason="PPO tests require stable-baselines3")

from srpdik.training.config import load_training_config  # noqa: E402
from srpdik.training.ppo_factory import (  # noqa: E402
    build_policy_kwargs,
    create_ppo,
    describe_policy,
    load_ppo,
    predict_action,
)


@pytest.fixture(scope="module")
def training_config():
    return load_training_config("ppo_smoke.json")


@pytest.fixture(scope="module")
def dummy_vec_env():
    """A shape-only stand-in: this file tests the policy contract, not the environment."""
    import gymnasium as gym
    from stable_baselines3.common.vec_env import DummyVecEnv

    class ShapeOnlyEnv(gym.Env):
        observation_space = gym.spaces.Box(-10.0, 10.0, (OBSERVATION_DIM,), dtype=np.float32)
        action_space = gym.spaces.Box(-1.0, 1.0, (ACTION_DIM,), dtype=np.float32)

        def reset(self, *, seed=None, options=None):
            return np.zeros(OBSERVATION_DIM, dtype=np.float32), {}

        def step(self, action):
            return np.zeros(OBSERVATION_DIM, dtype=np.float32), 0.0, False, False, {}

    return DummyVecEnv([lambda: ShapeOnlyEnv()])


@pytest.fixture(scope="module")
def model(dummy_vec_env, training_config):
    return create_ppo(dummy_vec_env, training_config.ppo, seed=0, device="cpu")


@pytest.fixture
def observation():
    rng = np.random.default_rng(3)
    return rng.normal(size=OBSERVATION_DIM).astype(np.float32)


# ---------------------------------------------------------------------------------------
# construction
# ---------------------------------------------------------------------------------------


def test_policy_kwargs_follow_the_config(training_config):
    import torch.nn as nn

    kwargs = build_policy_kwargs(training_config.ppo)
    assert kwargs["net_arch"] == {"pi": [256, 256], "vf": [256, 256]}
    assert kwargs["activation_fn"] is nn.Tanh


def test_model_is_created_with_the_locked_dimensions(model):
    summary = describe_policy(model)
    assert summary["observation_dim"] == OBSERVATION_DIM
    assert summary["action_dim"] == ACTION_DIM
    assert summary["trainable_parameters"] > 0
    assert summary["device"] == "cpu"


def test_one_shared_policy_not_two(model):
    """A single actor-critic serves both modes; the mode is observation index 61."""
    from stable_baselines3.common.policies import ActorCriticPolicy

    assert isinstance(model.policy, ActorCriticPolicy)
    assert model.policy.action_space.shape == (ACTION_DIM,)


def test_environment_space_mismatch_is_refused(training_config):
    import gymnasium as gym
    from stable_baselines3.common.vec_env import DummyVecEnv

    from srpdik.exceptions import TrainingConfigError

    class WrongEnv(gym.Env):
        observation_space = gym.spaces.Box(-1.0, 1.0, (61,), dtype=np.float32)
        action_space = gym.spaces.Box(-1.0, 1.0, (ACTION_DIM,), dtype=np.float32)

        def reset(self, *, seed=None, options=None):
            return np.zeros(61, dtype=np.float32), {}

        def step(self, action):
            return np.zeros(61, dtype=np.float32), 0.0, False, False, {}

    with pytest.raises(TrainingConfigError, match="observation space"):
        create_ppo(DummyVecEnv([lambda: WrongEnv()]), training_config.ppo, device="cpu")


# ---------------------------------------------------------------------------------------
# action contract
# ---------------------------------------------------------------------------------------


def test_actor_accepts_62d_and_emits_7d(model, observation):
    action = predict_action(model, observation, deterministic=True)
    assert action.shape == (ACTION_DIM,)


def test_action_is_finite_and_inside_the_action_space(model, observation):
    action = predict_action(model, observation, deterministic=True)
    assert np.all(np.isfinite(action))
    assert np.all(action >= -1.0) and np.all(action <= 1.0)
    assert model.action_space.contains(action.astype(np.float32))


def test_deterministic_inference_is_repeatable(model, observation):
    first = predict_action(model, observation, deterministic=True)
    for _ in range(4):
        assert np.array_equal(predict_action(model, observation, deterministic=True), first)


def test_stochastic_actions_vary(model, observation):
    model.set_random_seed(11)
    samples = [predict_action(model, observation, deterministic=False) for _ in range(8)]
    assert any(not np.array_equal(samples[0], other) for other in samples[1:])


def test_deterministic_and_stochastic_differ_at_least_once(model, observation):
    deterministic = predict_action(model, observation, deterministic=True)
    model.set_random_seed(5)
    stochastic = [predict_action(model, observation, deterministic=False) for _ in range(8)]
    assert any(not np.allclose(deterministic, sample) for sample in stochastic)


def test_batched_observations_produce_batched_actions(model):
    rng = np.random.default_rng(1)
    batch = rng.normal(size=(5, OBSERVATION_DIM)).astype(np.float32)
    actions = predict_action(model, batch, deterministic=True)
    assert actions.shape == (5, ACTION_DIM)
    assert np.all(np.isfinite(actions))


# ---------------------------------------------------------------------------------------
# save / load
# ---------------------------------------------------------------------------------------


def test_model_save_load_preserves_deterministic_inference(model, dummy_vec_env, tmp_path, observation):
    path = tmp_path / "model.zip"
    model.save(str(path))
    before = predict_action(model, observation, deterministic=True)

    restored = load_ppo(path, dummy_vec_env, device="cpu")
    after = predict_action(restored, observation, deterministic=True)
    assert np.array_equal(before, after)


def test_loaded_model_keeps_the_network_shape(model, dummy_vec_env, tmp_path):
    path = tmp_path / "model.zip"
    model.save(str(path))
    restored = load_ppo(path, dummy_vec_env, device="cpu")
    assert describe_policy(restored)["total_parameters"] == describe_policy(model)["total_parameters"]


# ---------------------------------------------------------------------------------------
# the residual -> safety -> locked DLS path
# ---------------------------------------------------------------------------------------


def test_actor_action_passes_through_residual_and_safety_before_dls(
    model, model_context, dls_config, sample_target, q_base
):
    """One PPO action produces one bounded residual, one safety decision, one full solve."""
    from srpdik.config import load_action_config, load_safety_config
    from srpdik.constants import MODE_TRACKING
    from srpdik.dls.solver import solve_dls_until_converged
    from srpdik.policy.action_projection import map_action_to_seed
    from srpdik.policy.safety_filter import select_safe_seed

    action_config = load_action_config()
    safety_config = load_safety_config()
    target_position, target_rotation = sample_target

    observation = np.zeros(OBSERVATION_DIM, dtype=np.float32)
    action = predict_action(model, observation, deterministic=True)

    mapping = map_action_to_seed(model_context, q_base, action, MODE_TRACKING, action_config)
    # The residual is bounded by beta*range and the per-joint cap -- never a free joint command.
    assert np.all(np.abs(mapping.delta_q) <= action_config.cap_for(MODE_TRACKING) + 1e-12)
    assert mapping.finite

    decision = select_safe_seed(
        model_context, mapping, target_position, target_rotation, dls_config, safety_config
    )
    # Whatever the decision, the solver starts from the seed the filter returned.
    expected_seed = mapping.q_projected if decision.accepted else mapping.q_base
    assert np.array_equal(decision.q_seed, expected_seed)

    result = solve_dls_until_converged(
        model_context, decision.q_seed, target_position, target_rotation, dls_config
    )
    assert result.is_finite()
    assert result.iterations >= 1


def test_zero_action_reproduces_pure_warm_start_dls(
    model_context, dls_config, sample_target, q_base
):
    """The identity that makes the paired comparison valid: a == 0 changes nothing."""
    from srpdik.config import load_action_config, load_safety_config
    from srpdik.constants import MODE_TRACKING
    from srpdik.dls.solver import solve_dls_until_converged
    from srpdik.policy.action_projection import map_action_to_seed
    from srpdik.policy.safety_filter import select_safe_seed

    target_position, target_rotation = sample_target
    mapping = map_action_to_seed(
        model_context, q_base, np.zeros(ACTION_DIM), MODE_TRACKING, load_action_config()
    )
    decision = select_safe_seed(
        model_context, mapping, target_position, target_rotation, dls_config, load_safety_config()
    )
    assert np.array_equal(decision.q_seed, np.asarray(q_base, dtype=np.float64))

    hybrid = solve_dls_until_converged(
        model_context, decision.q_seed, target_position, target_rotation, dls_config
    )
    baseline = solve_dls_until_converged(
        model_context, np.asarray(q_base, dtype=np.float64), target_position, target_rotation, dls_config
    )
    assert hybrid.iterations == baseline.iterations
    assert np.array_equal(hybrid.q_solution, baseline.q_solution)
