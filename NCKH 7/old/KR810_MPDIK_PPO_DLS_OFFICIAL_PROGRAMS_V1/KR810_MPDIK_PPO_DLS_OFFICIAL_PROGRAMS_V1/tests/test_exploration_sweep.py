"""Exploration sweep helpers: candidate config generation, sigma conversion, log_std validation."""

import numpy as np
import pytest

from srpdik.exceptions import TrainingConfigError
from srpdik.paths import config_path
from srpdik.training.config import load_training_config
from srpdik.training.exploration_sweep import (
    build_candidate_config_payload,
    candidate_id_for,
    sigma_of,
)


def test_sigma_of_matches_exp_of_log_std_init():
    for value in (-2.0, -1.0, 0.0, 1.0):
        assert sigma_of(value) == pytest.approx(float(np.exp(value)))


def test_candidate_id_is_stable_and_distinct():
    ids = {candidate_id_for(v) for v in (-2.0, -1.5, -1.0, -0.5, 0.0)}
    assert len(ids) == 5
    assert candidate_id_for(-2.0) == candidate_id_for(-2.0)
    assert candidate_id_for(-2.0) != candidate_id_for(2.0)


def test_build_candidate_config_payload_changes_only_log_std_init():
    base_path = config_path("ppo_sweep_base.json")
    baseline = build_candidate_config_payload(base_path, 0.0)
    candidate = build_candidate_config_payload(base_path, -2.0)

    assert candidate["policy"]["log_std_init"] == -2.0
    assert baseline["policy"]["log_std_init"] == 0.0

    # Every other key is untouched -- the sweep isolates log_std_init on purpose.
    candidate_without_log_std = dict(candidate)
    candidate_without_log_std["policy"] = {
        k: v for k, v in candidate["policy"].items() if k != "log_std_init"
    }
    baseline_without_log_std = dict(baseline)
    baseline_without_log_std["policy"] = {
        k: v for k, v in baseline["policy"].items() if k != "log_std_init"
    }
    assert candidate_without_log_std == baseline_without_log_std


def test_candidate_config_loads_and_validates(tmp_path):
    from srpdik.utils.json_io import dump_json

    base_path = config_path("ppo_sweep_base.json")
    payload = build_candidate_config_payload(base_path, -1.5)
    config_file = tmp_path / "candidate.json"
    dump_json(config_file, payload)

    config = load_training_config(config_file)
    assert config.ppo.log_std_init == pytest.approx(-1.5)


# ---- log_std_init config validation ----------------------------------------------------


def test_log_std_init_rejects_non_numeric_value(tmp_path):
    from srpdik.utils.json_io import dump_json

    base_path = config_path("ppo_sweep_base.json")
    payload = build_candidate_config_payload(base_path, 0.0)
    payload["policy"]["log_std_init"] = "not-a-number"
    config_file = tmp_path / "bad_candidate.json"
    dump_json(config_file, payload)

    with pytest.raises(TrainingConfigError, match="log_std_init"):
        load_training_config(config_file)


def test_log_std_init_rejects_non_finite_value(tmp_path):
    from srpdik.utils.json_io import dump_json

    base_path = config_path("ppo_sweep_base.json")
    payload = build_candidate_config_payload(base_path, 0.0)
    payload["policy"]["log_std_init"] = float("nan")
    config_file = tmp_path / "nan_candidate.json"
    dump_json(config_file, payload)

    with pytest.raises(TrainingConfigError, match="log_std_init"):
        load_training_config(config_file)
