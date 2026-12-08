"""MPDIK config loading/validation (fail-closed, mirrors ``srpdik.config``'s style)."""

import json
from pathlib import Path

import pytest

from srpdik.exceptions import SRPDIKConfigError
from srpdik.mpdik_config import (
    load_mpdik_action_config,
    load_mpdik_env_config,
    load_mpdik_full_config,
    load_mpdik_observation_config,
    load_mpdik_ppo_config,
    load_mpdik_reward_config,
)


def test_shipped_configs_load_and_validate():
    config = load_mpdik_full_config()
    assert config.observation.schema_version == "mpdik-18d-v1.0.0"
    assert config.action.action_dim == 7
    assert config.action.action_low == -1.0 and config.action.action_high == 1.0
    assert config.reward.timeout_reward == -3.0
    assert config.reward.incomplete_tcr == -0.003
    assert config.environment.task_mode in ("point_ik", "trajectory")
    assert config.ppo.observation_dim == 18
    assert config.ppo.action_dim == 7


def test_component_hashes_are_stable_across_reloads():
    a = load_mpdik_full_config()
    b = load_mpdik_full_config()
    assert a.component_hashes == b.component_hashes


def test_ppo_rollout_buffer_divides_batch_size():
    config = load_mpdik_ppo_config()
    buffer = config.n_steps * config.n_envs
    assert buffer >= config.batch_size
    assert buffer % config.batch_size == 0


def test_ppo_default_matches_paper_hyperparameters():
    config = load_mpdik_ppo_config()
    assert config.batch_size == 1024
    assert config.n_steps == 512
    assert config.learning_rate == pytest.approx(0.0002)
    assert config.ent_coef == pytest.approx(0.001)
    assert config.clip_range == pytest.approx(0.3)
    assert config.gamma == pytest.approx(0.99)
    assert config.gae_lambda == pytest.approx(0.99)
    assert config.n_epochs == 3
    assert config.actor_hidden_layers == [512, 512]
    assert config.critic_hidden_layers == [512, 512]
    assert config.seed >= 11
    assert config.total_timesteps_requested == 600000


def test_600k_config_requests_600000_timesteps():
    config = load_mpdik_ppo_config("mpdik_train_600k.json")
    assert config.total_timesteps_requested == 600000


def _write(tmp_path: Path, name: str, payload: dict) -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_observation_config_rejects_missing_method_marker(tmp_path):
    payload = json.loads(Path("configs/mpdik_observation_18d.json").read_text(encoding="utf-8"))
    del payload["method"]
    path = _write(tmp_path, "bad_obs.json", payload)
    with pytest.raises(SRPDIKConfigError):
        load_mpdik_observation_config(path)


def test_observation_config_rejects_srppo_method_marker(tmp_path):
    payload = json.loads(Path("configs/mpdik_observation_18d.json").read_text(encoding="utf-8"))
    payload["method"] = "srpdik"
    path = _write(tmp_path, "srppo_obs.json", payload)
    with pytest.raises(SRPDIKConfigError):
        load_mpdik_observation_config(path)


def test_observation_config_rejects_wrong_dim(tmp_path):
    payload = json.loads(Path("configs/mpdik_observation_18d.json").read_text(encoding="utf-8"))
    payload["observation_dim"] = 62
    path = _write(tmp_path, "wrong_dim.json", payload)
    with pytest.raises(SRPDIKConfigError):
        load_mpdik_observation_config(path)


def test_action_config_rejects_residual_mapping(tmp_path):
    payload = json.loads(Path("configs/mpdik_action_absolute.json").read_text(encoding="utf-8"))
    payload["mapping"] = "residual_seed_correction"
    path = _write(tmp_path, "residual.json", payload)
    with pytest.raises(SRPDIKConfigError):
        load_mpdik_action_config(path)


def test_action_config_rejects_unlocked_range(tmp_path):
    payload = json.loads(Path("configs/mpdik_action_absolute.json").read_text(encoding="utf-8"))
    payload["action_low"] = -2.0
    path = _write(tmp_path, "bad_range.json", payload)
    with pytest.raises(SRPDIKConfigError):
        load_mpdik_action_config(path)


def test_reward_config_rejects_wrong_timeout_reward(tmp_path):
    payload = json.loads(Path("configs/mpdik_reward_paper.json").read_text(encoding="utf-8"))
    payload["timeout_reward"] = -1.0
    path = _write(tmp_path, "bad_timeout.json", payload)
    with pytest.raises(SRPDIKConfigError):
        load_mpdik_reward_config(path)


def test_reward_config_rejects_arbitrary_incomplete_tcr(tmp_path):
    payload = json.loads(Path("configs/mpdik_reward_paper.json").read_text(encoding="utf-8"))
    payload["incomplete_tcr"] = -0.5
    path = _write(tmp_path, "bad_incomplete.json", payload)
    with pytest.raises(SRPDIKConfigError):
        load_mpdik_reward_config(path)


def test_reward_config_allows_documented_ablation_value(tmp_path):
    payload = json.loads(Path("configs/mpdik_reward_paper.json").read_text(encoding="utf-8"))
    payload["incomplete_tcr"] = -0.0015
    path = _write(tmp_path, "ablation.json", payload)
    config = load_mpdik_reward_config(path)
    assert config.incomplete_tcr == -0.0015


def test_env_config_rejects_unknown_task_mode(tmp_path):
    payload = json.loads(Path("configs/mpdik_env.json").read_text(encoding="utf-8"))
    payload["task_mode"] = "not_a_real_mode"
    path = _write(tmp_path, "bad_task_mode.json", payload)
    with pytest.raises(SRPDIKConfigError):
        load_mpdik_env_config(path)


def test_ppo_config_rejects_ragged_minibatch(tmp_path):
    payload = json.loads(Path("configs/mpdik_ppo_paper.json").read_text(encoding="utf-8"))
    payload["ppo"]["batch_size"] = 3000  # not a divisor of n_steps*n_envs
    path = _write(tmp_path, "ragged.json", payload)
    with pytest.raises(SRPDIKConfigError):
        load_mpdik_ppo_config(path)


def test_ppo_config_rejects_wrong_observation_dim(tmp_path):
    payload = json.loads(Path("configs/mpdik_ppo_paper.json").read_text(encoding="utf-8"))
    payload["dimensions"] = {"observation_dim": 62, "action_dim": 7}
    path = _write(tmp_path, "wrong_ppo_dim.json", payload)
    with pytest.raises(SRPDIKConfigError):
        load_mpdik_ppo_config(path)
