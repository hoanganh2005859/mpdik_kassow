"""Training / PPO / curriculum config validation.

These tests pin the policy decisions the loader is responsible for, not merely that JSON parses:
the locked observation/action dimensions, the refusal of an unearned tuning status, the rollout
divisibility rule, the development-only split, and the fact that a CLI flag that was never passed
does not erase a configured value.
"""

import json

import pytest

from srpdik.constants import ACTION_DIM, OBSERVATION_DIM
from srpdik.exceptions import TrainingConfigError
from srpdik.paths import config_path
from srpdik.training.config import (
    CURRICULUM_HORIZONS,
    load_curriculum_config,
    load_ppo_config,
    load_training_config,
)


def _write(path, payload):
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _smoke_payload():
    return json.loads(config_path("ppo_smoke.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------
# PPO block
# ---------------------------------------------------------------------------------------


def test_shipped_ppo_config_loads_and_pins_locked_dimensions():
    config = load_ppo_config("ppo_base.json")
    assert config.observation_dim == OBSERVATION_DIM
    assert config.action_dim == ACTION_DIM
    assert config.policy_class == "MlpPolicy"
    assert config.actor_hidden_layers == [256, 256]
    assert config.critic_hidden_layers == [256, 256]
    assert config.activation == "tanh"


def test_ppo_config_hash_is_stable_across_loads():
    assert load_ppo_config("ppo_base.json").config_hash == load_ppo_config(
        "ppo_base.json"
    ).config_hash


def test_ppo_config_rejects_wrong_observation_dim(tmp_path):
    payload = json.loads(config_path("ppo_base.json").read_text(encoding="utf-8"))
    payload["dimensions"]["observation_dim"] = 61
    path = _write(tmp_path / "bad.json", payload)
    with pytest.raises(TrainingConfigError, match="observation_dim"):
        load_ppo_config(path)


def test_ppo_config_rejects_recurrent_policy(tmp_path):
    payload = json.loads(config_path("ppo_base.json").read_text(encoding="utf-8"))
    payload["policy"]["policy_class"] = "MlpLstmPolicy"
    path = _write(tmp_path / "bad.json", payload)
    with pytest.raises(TrainingConfigError, match="policy_class"):
        load_ppo_config(path)


def test_ppo_config_rejects_unearned_tuned_status(tmp_path):
    payload = json.loads(config_path("ppo_base.json").read_text(encoding="utf-8"))
    payload["_status"] = "optimal"
    path = _write(tmp_path / "bad.json", payload)
    with pytest.raises(TrainingConfigError, match="_tuning_provenance"):
        load_ppo_config(path)


def test_ppo_config_requires_a_status(tmp_path):
    payload = json.loads(config_path("ppo_base.json").read_text(encoding="utf-8"))
    del payload["_status"]
    path = _write(tmp_path / "bad.json", payload)
    with pytest.raises(TrainingConfigError, match="_status"):
        load_ppo_config(path)


@pytest.mark.parametrize("field,value", [("learning_rate", 0.0), ("n_steps", 0), ("gamma", 1.5)])
def test_ppo_config_rejects_out_of_range_hyperparameters(tmp_path, field, value):
    payload = json.loads(config_path("ppo_base.json").read_text(encoding="utf-8"))
    payload["ppo"][field] = value
    path = _write(tmp_path / "bad.json", payload)
    with pytest.raises(TrainingConfigError, match=field):
        load_ppo_config(path)


def test_shipped_rollout_shape_divides_evenly():
    config = load_ppo_config("ppo_base.json")
    for n_envs in (1, 2, 4):
        config.validate_against_rollout(n_envs=n_envs)  # 2048*n % 64 == 0


def test_rollout_buffer_smaller_than_batch_is_rejected(tmp_path):
    payload = json.loads(config_path("ppo_base.json").read_text(encoding="utf-8"))
    payload["ppo"]["n_steps"] = 16
    payload["ppo"]["batch_size"] = 64
    config = load_ppo_config(_write(tmp_path / "small.json", payload))
    with pytest.raises(TrainingConfigError, match="smaller than"):
        config.validate_against_rollout(n_envs=1)


def test_ragged_minibatch_is_rejected(tmp_path):
    payload = json.loads(config_path("ppo_base.json").read_text(encoding="utf-8"))
    payload["ppo"]["n_steps"] = 100
    payload["ppo"]["batch_size"] = 64
    config = load_ppo_config(_write(tmp_path / "ragged.json", payload))
    with pytest.raises(TrainingConfigError, match="not divisible"):
        config.validate_against_rollout(n_envs=1)


# ---------------------------------------------------------------------------------------
# Curriculum
# ---------------------------------------------------------------------------------------


def test_shipped_curriculum_covers_the_locked_horizon_ladder():
    curriculum = load_curriculum_config("curriculum.json")
    assert tuple(stage.horizon for stage in curriculum.stages) == CURRICULUM_HORIZONS
    for stage in curriculum.stages:
        assert stage.timestep_budget > 0
        assert 0.0 <= stage.initialization_episode_fraction <= 1.0
        assert stage.tracking_episode_fraction == pytest.approx(
            1.0 - stage.initialization_episode_fraction
        )


def test_curriculum_rejects_a_horizon_off_the_ladder(tmp_path):
    payload = json.loads(config_path("curriculum.json").read_text(encoding="utf-8"))
    payload["stages"][0]["horizon"] = 5
    with pytest.raises(TrainingConfigError, match="locked ladder"):
        load_curriculum_config(_write(tmp_path / "bad.json", payload))


def test_curriculum_rejects_non_increasing_horizons(tmp_path):
    payload = json.loads(config_path("curriculum.json").read_text(encoding="utf-8"))
    payload["stages"] = [payload["stages"][1], payload["stages"][0]]
    with pytest.raises(TrainingConfigError, match="strictly increase"):
        load_curriculum_config(_write(tmp_path / "bad.json", payload))


def test_curriculum_rejects_a_missing_acceptance_gate_key(tmp_path):
    payload = json.loads(config_path("curriculum.json").read_text(encoding="utf-8"))
    del payload["stages"][0]["acceptance_gate"]["max_degradation_rate"]
    with pytest.raises(TrainingConfigError, match="acceptance_gate is missing"):
        load_curriculum_config(_write(tmp_path / "bad.json", payload))


# ---------------------------------------------------------------------------------------
# Training config
# ---------------------------------------------------------------------------------------


def test_shipped_training_configs_load():
    for name in ("train.json", "ppo_smoke.json"):
        config = load_training_config(name)
        assert config.split == "development"
        assert config.ppo.observation_dim == OBSERVATION_DIM
        assert len(config.curriculum) >= 1


def test_smoke_config_excludes_the_binary_observation_flags():
    config = load_training_config("ppo_smoke.json")
    assert config.normalization.exclude_indices == (57, 61)


def test_none_overrides_do_not_erase_configured_values():
    """A CLI flag that was never passed must leave the file value alone."""
    baseline = load_training_config("ppo_smoke.json")
    overridden = load_training_config(
        "ppo_smoke.json",
        overrides={"seed": None, "trajectory_limit": None, "trial_limit": None, "device": None},
    )
    assert overridden.sampler.trajectory_limit == baseline.sampler.trajectory_limit
    assert overridden.sampler.trial_limit == baseline.sampler.trial_limit
    assert overridden.seed == baseline.seed


def test_overrides_are_applied_when_supplied():
    config = load_training_config(
        "ppo_smoke.json",
        overrides={"seed": 7, "total_timesteps": 128, "trial_limit": 3, "device": "cpu"},
    )
    assert config.seed == 7
    assert config.total_timesteps == 128
    assert config.sampler.trial_limit == 3


def test_horizon_override_selects_a_single_stage():
    config = load_training_config("ppo_smoke.json", overrides={"horizon": 8})
    assert [stage.stage_id for stage in config.curriculum.stages] == ["h8"]
    assert config.sampler.horizon == 8


def test_horizon_override_rejects_a_stage_that_does_not_exist():
    with pytest.raises(TrainingConfigError, match="does not match any stage"):
        load_training_config("ppo_smoke.json", overrides={"horizon": 400})


def test_training_config_refuses_a_non_development_split(tmp_path):
    payload = _smoke_payload()
    payload["run"]["split"] = "validation"
    with pytest.raises(TrainingConfigError, match="development"):
        load_training_config(_write(tmp_path / "bad.json", payload))


def test_training_config_refuses_frozen_test_split(tmp_path):
    payload = _smoke_payload()
    payload["run"]["split"] = "frozen_test"
    with pytest.raises(TrainingConfigError, match="development"):
        load_training_config(_write(tmp_path / "bad.json", payload))


def test_training_config_refuses_stochastic_evaluation(tmp_path):
    payload = _smoke_payload()
    payload["evaluation"]["deterministic"] = False
    with pytest.raises(TrainingConfigError, match="deterministic"):
        load_training_config(_write(tmp_path / "bad.json", payload))


def test_training_config_refuses_a_ragged_rollout(tmp_path):
    payload = _smoke_payload()
    payload["ppo"]["n_steps"] = 100
    payload["ppo"]["batch_size"] = 32
    with pytest.raises(TrainingConfigError, match="not divisible"):
        load_training_config(_write(tmp_path / "bad.json", payload))


def test_resolved_training_config_round_trips_to_json():
    config = load_training_config("ppo_smoke.json")
    payload = config.as_dict()
    assert json.loads(json.dumps(payload))["ppo"]["n_steps"] == config.ppo.n_steps


def test_locked_beta_invariant_is_reasserted_at_run_assembly():
    from srpdik.config import load_action_config
    from srpdik.training.config import assert_action_scales_consistent

    assert_action_scales_consistent(load_action_config())
