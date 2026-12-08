"""Curriculum progression, gates and state persistence.

The property under test throughout: **progression is driven by stage-local timesteps.** The
global counter exists for logging and the run budget; if it ever gated a transition, a stage
entered late in a run would advance the moment it started.
"""

import json

import pytest

from srpdik.exceptions import CurriculumError
from srpdik.training.config import load_curriculum_config, load_training_config
from srpdik.training.curriculum import (
    STATUS_COMPLETE,
    STATUS_FAILED,
    Curriculum,
    CurriculumState,
)


@pytest.fixture
def curriculum_config():
    return load_training_config("ppo_smoke.json").curriculum


@pytest.fixture
def curriculum(curriculum_config):
    return Curriculum(curriculum_config)


def _passing_summary():
    return {
        "standard_success_rate": 0.9,
        "degradation_rate": 0.0,
        "rescue_rate": 0.1,
        "safety_fallback_rate": 0.2,
        "all_metrics_finite": True,
    }


def _failing_summary():
    return {
        "standard_success_rate": 0.9,
        "degradation_rate": 0.0,
        "rescue_rate": 0.1,
        "safety_fallback_rate": 0.2,
        "all_metrics_finite": False,
    }


# ---------------------------------------------------------------------------------------
# counters
# ---------------------------------------------------------------------------------------


def test_starts_on_the_first_stage(curriculum):
    assert curriculum.state.stage_index == 0
    assert curriculum.stage.stage_id == "h1"
    assert curriculum.stage.horizon == 1
    assert curriculum.state.stage_local_timestep == 0


def test_record_steps_advances_both_counters(curriculum):
    curriculum.record_steps(100)
    curriculum.record_steps(50)
    assert curriculum.state.stage_local_timestep == 150
    assert curriculum.state.global_timestep == 150


def test_stage_budget_is_measured_stage_locally(curriculum):
    budget = curriculum.stage.timestep_budget
    curriculum.record_steps(budget - 1)
    assert not curriculum.stage_budget_exhausted()
    assert curriculum.stage_budget_remaining() == 1
    curriculum.record_steps(1)
    assert curriculum.stage_budget_exhausted()
    assert curriculum.stage_budget_remaining() == 0


def test_stage_local_counter_resets_on_advance(curriculum):
    curriculum.record_steps(curriculum.stage.timestep_budget)
    global_before = curriculum.state.global_timestep
    curriculum.record_evaluation(_passing_summary())
    assert curriculum.evaluate_gate(_passing_summary())[0]
    assert curriculum.advance() is True

    assert curriculum.state.stage_local_timestep == 0
    assert curriculum.state.global_timestep == global_before  # global is NOT reset
    assert curriculum.stage.stage_id == "h8"


def test_a_large_global_counter_does_not_advance_a_fresh_stage(curriculum):
    """The whole point of stage-local progression."""
    curriculum.record_steps(curriculum.stage.timestep_budget)
    curriculum.record_evaluation(_passing_summary())
    curriculum.advance()

    curriculum.set_global_timestep(10_000_000)
    assert curriculum.state.stage_local_timestep == 0
    assert not curriculum.stage_budget_exhausted()
    assert curriculum.stage_budget_remaining() == curriculum.stage.timestep_budget


def test_advance_through_the_last_stage_completes_the_curriculum(curriculum):
    for _ in range(len(curriculum.config)):
        curriculum.record_steps(curriculum.stage.timestep_budget)
        curriculum.record_evaluation(_passing_summary())
        more = curriculum.advance()
    assert more is False
    assert curriculum.finished
    assert curriculum.state.status == STATUS_COMPLETE
    assert curriculum.state.completed_stages == ["h1", "h8"]


def test_negative_step_counts_are_refused(curriculum):
    with pytest.raises(CurriculumError, match="negative"):
        curriculum.record_steps(-1)


# ---------------------------------------------------------------------------------------
# gates
# ---------------------------------------------------------------------------------------


def test_gate_requires_at_least_one_evaluation(curriculum):
    passed, reasons = curriculum.evaluate_gate(_passing_summary())
    assert not passed
    assert any("evaluation" in reason for reason in reasons)


def test_gate_fails_without_a_summary(curriculum):
    curriculum.record_evaluation(_passing_summary())
    passed, reasons = curriculum.evaluate_gate(None)
    assert not passed
    assert "no evaluation summary available" in reasons


def test_gate_fails_on_non_finite_metrics(curriculum):
    curriculum.record_evaluation(_failing_summary())
    passed, reasons = curriculum.evaluate_gate(_failing_summary())
    assert not passed
    assert any("non-finite" in reason for reason in reasons)


def test_gate_fails_on_excess_degradation(curriculum_config):
    curriculum = Curriculum(load_curriculum_config("curriculum.json"))
    curriculum.record_evaluation(_passing_summary())
    curriculum.record_evaluation(_passing_summary())
    summary = _passing_summary()
    summary["degradation_rate"] = 0.5
    passed, reasons = curriculum.evaluate_gate(summary)
    assert not passed
    assert any("degradation_rate" in reason for reason in reasons)


def test_gate_fails_on_low_success_rate():
    curriculum = Curriculum(load_curriculum_config("curriculum.json"))
    curriculum.record_evaluation(_passing_summary())
    curriculum.record_evaluation(_passing_summary())
    summary = _passing_summary()
    summary["standard_success_rate"] = 0.1
    passed, reasons = curriculum.evaluate_gate(summary)
    assert not passed
    assert any("standard_success_rate" in reason for reason in reasons)


def test_failed_gate_does_not_advance_the_stage(curriculum):
    curriculum.record_steps(curriculum.stage.timestep_budget)
    curriculum.record_evaluation(_failing_summary())
    passed, reasons = curriculum.evaluate_gate(_failing_summary())
    assert not passed

    action = curriculum.fail_stage(reasons)
    assert action == "restore_best_checkpoint"
    assert curriculum.state.stage_index == 0
    assert curriculum.stage.stage_id == "h1"
    assert curriculum.state.stage_local_timestep == 0  # retry restarts the stage-local clock
    assert curriculum.state.stage_retries == 1


def test_retry_budget_is_finite(curriculum):
    reasons = ["forced"]
    assert curriculum.fail_stage(reasons) == "restore_best_checkpoint"
    assert curriculum.fail_stage(reasons) == "stop"
    assert curriculum.state.status == STATUS_FAILED
    assert curriculum.state.stage_index == 0


# ---------------------------------------------------------------------------------------
# persistence / resume
# ---------------------------------------------------------------------------------------


def test_state_round_trips_through_json(tmp_path, curriculum):
    curriculum.record_steps(300)
    curriculum.record_evaluation(_passing_summary())
    curriculum.state.stage_episode_cursor = 17
    path = curriculum.save(tmp_path / "curriculum_state.json")

    restored = Curriculum.load(path, curriculum.config)
    assert restored.state.stage_index == curriculum.state.stage_index
    assert restored.state.stage_id == curriculum.state.stage_id
    assert restored.state.stage_local_timestep == 300
    assert restored.state.global_timestep == 300
    assert restored.state.stage_episode_cursor == 17
    assert restored.state.stage_evaluations == 1


def test_resume_continues_the_same_stage_and_local_timestep(tmp_path, curriculum):
    curriculum.record_steps(curriculum.stage.timestep_budget)
    curriculum.record_evaluation(_passing_summary())
    curriculum.advance()
    curriculum.record_steps(200)
    path = curriculum.save(tmp_path / "state.json")

    restored = Curriculum.load(path, curriculum.config)
    assert restored.stage.stage_id == "h8"
    assert restored.state.stage_local_timestep == 200
    assert restored.stage_budget_remaining() == restored.stage.timestep_budget - 200


def test_resume_refuses_a_different_curriculum(tmp_path, curriculum):
    path = curriculum.save(tmp_path / "state.json")
    other = load_curriculum_config("curriculum.json")
    with pytest.raises(CurriculumError, match="different ladder"):
        Curriculum.load(path, other)


def test_resume_refuses_a_corrupt_state_version(tmp_path, curriculum):
    path = curriculum.save(tmp_path / "state.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["version"] = "curriculum-state-v0.0.1"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(CurriculumError, match="version"):
        Curriculum.load(path, curriculum.config)


def test_resume_refuses_a_missing_state_file(tmp_path, curriculum):
    with pytest.raises(CurriculumError, match="not found"):
        Curriculum.load(tmp_path / "nope.json", curriculum.config)


def test_state_with_a_mismatched_stage_id_is_refused(curriculum_config):
    state = CurriculumState(
        curriculum_hash=curriculum_config.config_hash, stage_index=0, stage_id="h999"
    )
    with pytest.raises(CurriculumError, match="does not match stage"):
        Curriculum(curriculum_config, state)


def test_history_records_every_transition(curriculum):
    curriculum.record_steps(curriculum.stage.timestep_budget)
    curriculum.record_evaluation(_passing_summary())
    curriculum.advance()
    events = [entry["event"] for entry in curriculum.state.history]
    assert "evaluation" in events
    assert "stage_passed" in events
