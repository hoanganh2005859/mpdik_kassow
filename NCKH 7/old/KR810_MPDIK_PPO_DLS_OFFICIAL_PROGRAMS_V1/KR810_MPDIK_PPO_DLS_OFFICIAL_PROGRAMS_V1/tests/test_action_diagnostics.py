"""Per-joint action-distribution diagnostics: shape, raw/bounded/residual separation, rejections."""

import numpy as np
import pytest

from srpdik.config import load_env_config
from srpdik.constants import ACTION_DIM, NUM_JOINTS
from srpdik.data.dataset_v2 import DatasetV2
from srpdik.envs import SRPPODLSEnv
from srpdik.training.action_diagnostics import (
    ACTION_DISTRIBUTION_COLUMNS,
    learned_log_std,
    per_joint_statistics,
    safety_rejection_breakdown,
)
from srpdik.training.paired_evaluation import METHOD_ZERO_ACTION, PairedDevEvaluator

pytest.importorskip("torch", reason="log_std diagnostics require torch")
pytest.importorskip("stable_baselines3", reason="log_std diagnostics require stable-baselines3")

from srpdik.training.config import load_training_config  # noqa: E402
from srpdik.training.ppo_factory import create_ppo  # noqa: E402


@pytest.fixture(scope="module")
def development_dataset(dataset_root):
    return DatasetV2(dataset_root, split="development", training_mode=True)


@pytest.fixture(scope="module")
def env_config():
    return load_env_config("smoke_env.json")


@pytest.fixture
def zero_action_rows(dataset_root, env_config, development_dataset):
    evaluator = PairedDevEvaluator(
        dataset_root,
        env_config,
        development_dataset,
        num_episodes=2,
        horizon=4,
        initialization_episode_fraction=0.5,
        seed=7,
        trajectory_limit=2,
        trial_limit=6,
        max_burn_in_waypoints=4,
    )
    return evaluator.run(model=None, methods=(METHOD_ZERO_ACTION,))


@pytest.fixture(scope="module")
def dummy_model():
    """A shape-only PPO model, exactly like test_ppo_policy.py's -- no environment needed."""
    import gymnasium as gym
    from stable_baselines3.common.vec_env import DummyVecEnv

    from srpdik.constants import OBSERVATION_DIM

    class ShapeOnlyEnv(gym.Env):
        observation_space = gym.spaces.Box(-10.0, 10.0, (OBSERVATION_DIM,), dtype=np.float32)
        action_space = gym.spaces.Box(-1.0, 1.0, (ACTION_DIM,), dtype=np.float32)

        def reset(self, *, seed=None, options=None):
            return np.zeros(OBSERVATION_DIM, dtype=np.float32), {}

        def step(self, action):
            return np.zeros(OBSERVATION_DIM, dtype=np.float32), 0.0, False, False, {}

    vec_env = DummyVecEnv([lambda: ShapeOnlyEnv()])
    config = load_training_config("ppo_smoke.json")
    return create_ppo(vec_env, config.ppo, seed=0, device="cpu")


# ---- per-joint statistics --------------------------------------------------------------


def test_per_joint_statistics_has_one_row_per_joint(zero_action_rows):
    stats = per_joint_statistics(zero_action_rows)
    assert len(stats) == NUM_JOINTS
    for i, row in enumerate(stats):
        assert row["joint_index"] == i
        assert set(row) == set(ACTION_DISTRIBUTION_COLUMNS)


def test_zero_action_per_joint_statistics_are_all_zero(zero_action_rows):
    stats = per_joint_statistics(zero_action_rows)
    for row in stats:
        assert row["mean_raw_action"] == 0.0
        assert row["mean_bounded_action"] == 0.0
        assert row["mean_residual_magnitude_rad"] == 0.0
        assert row["fraction_clipped"] == 0.0


def test_per_joint_statistics_with_no_rows_returns_nan_placeholders():
    stats = per_joint_statistics([])
    assert len(stats) == NUM_JOINTS
    assert all(np.isnan(row["mean_raw_action"]) for row in stats)


# ---- learned log_std --------------------------------------------------------------------


def test_learned_log_std_has_one_value_per_joint(dummy_model):
    log_std = learned_log_std(dummy_model)
    assert len(log_std) == ACTION_DIM
    assert all(np.isfinite(v) for v in log_std)


def test_per_joint_statistics_reports_sigma_from_learned_log_std(dummy_model, zero_action_rows):
    log_std = learned_log_std(dummy_model)
    stats = per_joint_statistics(zero_action_rows, learned_log_std=log_std)
    for i, row in enumerate(stats):
        assert row["learned_log_std"] == pytest.approx(log_std[i])
        assert row["learned_sigma"] == pytest.approx(float(np.exp(log_std[i])))


# ---- raw / bounded / residual / projected / seed stay distinct -------------------------


def test_action_projection_fields_are_distinct_for_a_large_action(dataset_root, env_config):
    """A raw action outside [-1,1] must show up differently in each of the five vectors."""
    env = SRPPODLSEnv(dataset_root, config_name="smoke_env.json")
    try:
        env.reset(seed=0)
        action = np.full(ACTION_DIM, 1.5, dtype=np.float32)  # deliberately out of [-1, 1]
        _, _, _, _, info = env.step(action)
        projection = info["action_projection"]
        raw = np.asarray(projection["raw_action"])
        bounded = np.asarray(projection["bounded_action"])
        delta_q = np.asarray(projection["delta_q"])
        q_candidate = np.asarray(projection["q_candidate"])

        assert np.allclose(raw, 1.5)
        assert np.allclose(bounded, 1.0)  # clipped to the action space
        assert not np.allclose(raw, delta_q)  # residual is in radians, not [-1,1]
        assert not np.allclose(bounded, q_candidate)  # candidate is an absolute joint config
    finally:
        env.close()


def test_action_projection_is_present_and_finite_on_every_step(dataset_root, env_config):
    env = SRPPODLSEnv(dataset_root, config_name="smoke_env.json")
    try:
        env.reset(seed=1)
        _, _, _, _, info = env.step(np.zeros(ACTION_DIM, dtype=np.float32))
        projection = info["action_projection"]
        for key in ("raw_action", "bounded_action", "delta_q", "q_candidate", "q_projected", "q_seed"):
            values = np.asarray(projection[key])
            assert values.shape == (NUM_JOINTS,)
            assert np.all(np.isfinite(values))
    finally:
        env.close()


# ---- safety rejection breakdown ---------------------------------------------------------


def test_safety_rejection_breakdown_sums_to_all_rows():
    rows = [
        {"safety_reason": "accepted", "action_norm": 0.1, "_action_projection": None},
        {"safety_reason": "accepted", "action_norm": 0.2, "_action_projection": None},
        {"safety_reason": "probe_degradation", "action_norm": 1.5, "_action_projection": None},
    ]
    breakdown = safety_rejection_breakdown(rows)
    total = sum(entry["count"] for entry in breakdown)
    assert total == len(rows)
    reasons = {entry["reason"]: entry for entry in breakdown}
    assert reasons["accepted"]["count"] == 2
    assert reasons["probe_degradation"]["count"] == 1
    assert reasons["probe_degradation"]["fraction_of_rejections"] == 1.0
