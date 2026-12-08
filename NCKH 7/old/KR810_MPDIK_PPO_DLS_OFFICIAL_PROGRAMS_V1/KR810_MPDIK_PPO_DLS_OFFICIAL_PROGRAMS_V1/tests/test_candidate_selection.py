"""Development lexicographic checkpoint/candidate selection rule."""

import pytest

from srpdik.training.candidate_selection import (
    CANDIDATE_SELECTION_RULE,
    candidate_rank_key,
    select_best_candidate,
    selection_record,
)


def _summary(**overrides):
    base = {
        "all_metrics_finite": True,
        "degradation_rate": 0.0,
        "standard_success_rate": 0.5,
        "rescue_rate": 0.1,
        "safety_fallback_rate": 0.1,
        "action_saturation_rate": 0.0,
        "mean_iteration_delta": 0.0,
        "mean_reward": 0.0,
    }
    base.update(overrides)
    return base


def test_finite_beats_non_finite_regardless_of_other_fields():
    finite = ("finite", _summary(standard_success_rate=0.0, rescue_rate=0.0, mean_reward=-100.0))
    non_finite = ("broken", _summary(all_metrics_finite=False, standard_success_rate=1.0, mean_reward=1e9))
    best_id, _, _ = select_best_candidate([finite, non_finite])
    assert best_id == "finite"


def test_degradation_dominates_over_success_and_reward():
    low_degradation = ("low_deg", _summary(degradation_rate=0.01, standard_success_rate=0.1, mean_reward=-10.0))
    high_success = ("high_success", _summary(degradation_rate=0.5, standard_success_rate=0.9, mean_reward=100.0))
    best_id, _, _ = select_best_candidate([low_degradation, high_success])
    assert best_id == "low_deg"


def test_rescue_breaks_a_degradation_and_success_tie():
    a = ("a", _summary(rescue_rate=0.05))
    b = ("b", _summary(rescue_rate=0.2))
    best_id, _, _ = select_best_candidate([a, b])
    assert best_id == "b"


def test_fallback_and_saturation_are_lower_is_better():
    low_fallback = ("low_fallback", _summary(safety_fallback_rate=0.05, action_saturation_rate=0.4))
    low_saturation = ("low_saturation", _summary(safety_fallback_rate=0.4, action_saturation_rate=0.05))
    # low_fallback wins because fallback is compared before saturation in the rule order.
    best_id, _, _ = select_best_candidate([low_fallback, low_saturation])
    assert best_id == "low_fallback"


def test_iteration_delta_breaks_a_tie_before_reward():
    better_iterations = ("better_iter", _summary(mean_iteration_delta=-1.0, mean_reward=-5.0))
    worse_iterations = ("worse_iter", _summary(mean_iteration_delta=2.0, mean_reward=100.0))
    best_id, _, _ = select_best_candidate([better_iterations, worse_iterations])
    assert best_id == "better_iter"


def test_reward_only_breaks_a_full_tie():
    a = ("a", _summary(mean_reward=-1.0))
    b = ("b", _summary(mean_reward=1.0))
    best_id, _, _ = select_best_candidate([a, b])
    assert best_id == "b"


def test_select_best_candidate_requires_at_least_one():
    with pytest.raises(ValueError):
        select_best_candidate([])


def test_selection_record_contains_rule_and_full_ranking():
    candidates = [("a", _summary(mean_reward=1.0)), ("b", _summary(mean_reward=-1.0))]
    record = selection_record(candidates, selected_id="a")
    assert record["selected_candidate_id"] == "a"
    assert record["rule"] == list(CANDIDATE_SELECTION_RULE)
    assert {entry["candidate_id"] for entry in record["ranking"]} == {"a", "b"}
    assert record["ranking"][0]["candidate_id"] == "a"


def test_rank_key_treats_non_finite_fields_as_worst_case():
    key = candidate_rank_key(_summary(degradation_rate=float("nan")))
    # A NaN degradation must not accidentally rank as "better" than any real value.
    finite_key = candidate_rank_key(_summary(degradation_rate=0.9))
    assert key < finite_key
