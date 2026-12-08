"""Paired reward: rescue/degradation truth table, gates, and finiteness discipline."""

import numpy as np
import pytest

from srpdik.config import load_reward_config
from srpdik.constants import MODE_INITIALIZATION, MODE_TRACKING
from srpdik.dls.solver import DLSResult
from srpdik.exceptions import RewardError, SRPDIKConfigError
from srpdik.policy.reward import compute_paired_reward
from srpdik.policy.safety_filter import SafetyReason


@pytest.fixture(scope="module")
def reward_config():
    return load_reward_config()


def make_result(
    *,
    position_error_m=0.0005,
    orientation_error_deg=0.5,
    iterations=10,
    success=True,
    failure_reason=None,
    q_solution=None,
):
    """A synthetic DLSResult. Defaults comfortably satisfy the strict tier."""
    return DLSResult(
        q_solution=np.zeros(7) if q_solution is None else np.asarray(q_solution, dtype=np.float64),
        success=success,
        iterations=iterations,
        position_error_m=position_error_m,
        orientation_error_rad=np.radians(orientation_error_deg),
        orientation_error_deg=orientation_error_deg,
        solve_time_ms=1.0,
        sigma_min=0.2,
        condition_number=10.0,
        damping=0.001,
        joint_limit_violation=False,
        minimum_joint_limit_margin=0.5,
        failure_reason=failure_reason,
    )


FAILED = dict(position_error_m=0.5, orientation_error_deg=30.0, success=False,
              failure_reason="stagnation", iterations=300)


class FakeSafety:
    """Minimal stand-in for a SafetyDecision, so reward tests stay independent of the filter."""

    def __init__(self, accepted=True, fallback_used=False, reason=SafetyReason.ACCEPTED,
                 margin=0.5, sigma=0.2):
        self.accepted = accepted
        self.fallback_used = fallback_used
        self.reason = reason
        self.base_margin = margin
        self.proposal_margin = margin
        self.base_sigma_min = sigma
        self.proposal_sigma_min = sigma


def score(baseline, hybrid, reward_config, success_tiers, *, mode=MODE_TRACKING,
          action=None, safety=None, **kwargs):
    return compute_paired_reward(
        baseline=baseline,
        hybrid=hybrid,
        action=np.zeros(7) if action is None else action,
        safety_decision=safety or FakeSafety(),
        mode=mode,
        reward_config=reward_config,
        success_tiers=success_tiers,
        **kwargs,
    )


# ---- rescue / degradation ---------------------------------------------------------------


def test_rescue_is_rewarded(reward_config, success_tiers):
    breakdown = score(make_result(**FAILED), make_result(), reward_config, success_tiers)
    assert breakdown.flags["rescue"] is True
    assert breakdown.components["rescue"] > 0.0
    assert breakdown.components["degradation"] == 0.0


def test_degradation_is_penalized(reward_config, success_tiers):
    breakdown = score(make_result(), make_result(**FAILED), reward_config, success_tiers)
    assert breakdown.flags["degradation"] is True
    assert breakdown.components["degradation"] < 0.0
    assert breakdown.components["rescue"] == 0.0


def test_degradation_outweighs_rescue(reward_config, success_tiers):
    """Do-no-harm has hard priority: losing a task must cost more than saving one gains."""
    rescue = score(make_result(**FAILED), make_result(), reward_config, success_tiers)
    degradation = score(make_result(), make_result(**FAILED), reward_config, success_tiers)
    assert abs(degradation.components["degradation"]) > abs(rescue.components["rescue"])


def test_both_succeed_gives_no_rescue_or_degradation(reward_config, success_tiers):
    breakdown = score(make_result(), make_result(), reward_config, success_tiers)
    assert breakdown.components["rescue"] == 0.0
    assert breakdown.components["degradation"] == 0.0


def test_config_rejects_rescue_outweighing_degradation(tmp_path):
    import json
    from srpdik.paths import config_path

    payload = json.loads(config_path("reward.json").read_text(encoding="utf-8"))
    payload["modes"]["tracking"]["c_rescue"] = 99.0
    bad = tmp_path / "reward.json"
    bad.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(SRPDIKConfigError, match="c_degradation > c_rescue"):
        load_reward_config(bad)


# ---- error and iteration improvement ------------------------------------------------------


def test_error_improvement_rewards_a_more_accurate_hybrid(reward_config, success_tiers):
    baseline = make_result(position_error_m=0.0009, orientation_error_deg=0.9)
    better = make_result(position_error_m=0.0001, orientation_error_deg=0.1)
    worse = make_result(position_error_m=0.0009, orientation_error_deg=0.95)
    assert score(baseline, better, reward_config, success_tiers).components["error_improvement"] > 0
    assert score(baseline, worse, reward_config, success_tiers).components["error_improvement"] <= 0


def test_iteration_improvement_only_when_both_succeed(reward_config, success_tiers):
    both = score(
        make_result(iterations=100), make_result(iterations=10), reward_config, success_tiers
    )
    assert both.flags["iteration_gate"] is True
    assert both.components["iteration_improvement"] > 0.0


def test_iteration_reward_is_zero_when_hybrid_fails(reward_config, success_tiers):
    """A hybrid that stops early on stagnation must not be paid for being fast."""
    breakdown = score(
        make_result(iterations=300),
        make_result(iterations=5, **{k: v for k, v in FAILED.items() if k != "iterations"}),
        reward_config,
        success_tiers,
    )
    assert breakdown.flags["iteration_gate"] is False
    assert breakdown.components["iteration_improvement"] == 0.0


def test_iteration_reward_is_zero_when_baseline_fails(reward_config, success_tiers):
    breakdown = score(make_result(**FAILED), make_result(iterations=5), reward_config, success_tiers)
    assert breakdown.flags["iteration_gate"] is False
    assert breakdown.components["iteration_improvement"] == 0.0


# ---- penalties -----------------------------------------------------------------------------


def test_action_penalty_grows_with_action_magnitude(reward_config, success_tiers):
    small = score(make_result(), make_result(), reward_config, success_tiers, action=np.full(7, 0.1))
    large = score(make_result(), make_result(), reward_config, success_tiers, action=np.ones(7))
    assert large.components["action_penalty"] < small.components["action_penalty"] < 0.0


def test_fallback_is_penalized_and_action_penalty_still_applies(reward_config, success_tiers):
    """Design section 10.3: riding the fallback must not be free."""
    breakdown = score(
        make_result(), make_result(), reward_config, success_tiers,
        action=np.ones(7),
        safety=FakeSafety(accepted=False, fallback_used=True, reason=SafetyReason.PROBE_DEGRADATION),
    )
    assert breakdown.components["fallback_penalty"] < 0.0
    assert breakdown.components["action_penalty"] < 0.0


def test_low_margin_and_low_sigma_are_penalized(reward_config, success_tiers):
    safe = score(make_result(), make_result(), reward_config, success_tiers,
                 safety=FakeSafety(margin=0.9, sigma=0.9))
    risky = score(make_result(), make_result(), reward_config, success_tiers,
                  safety=FakeSafety(margin=0.001, sigma=0.001))
    assert risky.components["limit_penalty"] < safe.components["limit_penalty"]
    assert risky.components["singularity_penalty"] < safe.components["singularity_penalty"]
    assert safe.components["limit_penalty"] == 0.0


# ---- smoothness gates ------------------------------------------------------------------------


def _differences(magnitude):
    return {
        "delta1": np.full(7, magnitude),
        "delta2": np.full(7, magnitude),
        "delta3": np.full(7, magnitude),
    }


def test_smoothness_rewards_a_smoother_successful_hybrid(reward_config, success_tiers):
    breakdown = score(
        make_result(), make_result(), reward_config, success_tiers,
        baseline_differences=_differences(0.05),
        hybrid_differences=_differences(0.001),
    )
    assert breakdown.flags["smoothness_gate"] is True
    assert breakdown.components["smoothness"] > 0.0


def test_smoothness_is_disabled_when_the_hybrid_fails(reward_config, success_tiers):
    """No reward for standing still while missing the pose."""
    breakdown = score(
        make_result(), make_result(**FAILED), reward_config, success_tiers,
        baseline_differences=_differences(0.05),
        hybrid_differences=_differences(0.0),
    )
    assert breakdown.flags["smoothness_gate"] is False
    assert breakdown.components["smoothness"] == 0.0


def test_smoothness_is_disabled_when_history_did_not_succeed(reward_config, success_tiers):
    breakdown = score(
        make_result(), make_result(), reward_config, success_tiers,
        baseline_differences=_differences(0.05),
        hybrid_differences=_differences(0.0),
        history_success_ok=False,
    )
    assert breakdown.flags["smoothness_gate"] is False
    assert breakdown.components["smoothness"] == 0.0


def test_initialization_mode_gets_no_smoothness_reward(reward_config, success_tiers):
    """Design section 11.6: no valid 2nd/3rd-difference history at a true trial start."""
    breakdown = score(
        make_result(), make_result(), reward_config, success_tiers, mode=MODE_INITIALIZATION,
        baseline_differences=_differences(0.05),
        hybrid_differences=_differences(0.0),
    )
    assert breakdown.components["smoothness"] == 0.0


def test_smoothness_order_is_skipped_when_history_is_absent(reward_config, success_tiers):
    """A missing difference is skipped, not scored as a fabricated zero."""
    breakdown = score(
        make_result(), make_result(), reward_config, success_tiers,
        baseline_differences={"delta1": np.full(7, 0.05), "delta2": None, "delta3": None},
        hybrid_differences={"delta1": np.zeros(7), "delta2": None, "delta3": None},
    )
    assert breakdown.flags["smoothness_orders_active"] == ("delta1",)


# ---- finiteness ---------------------------------------------------------------------------------


def test_every_reward_is_finite_across_the_truth_table(reward_config, success_tiers):
    for baseline in (make_result(), make_result(**FAILED)):
        for hybrid in (make_result(), make_result(**FAILED)):
            for mode in (MODE_INITIALIZATION, MODE_TRACKING):
                breakdown = score(baseline, hybrid, reward_config, success_tiers, mode=mode)
                assert np.isfinite(breakdown.total)
                assert all(np.isfinite(v) for v in breakdown.components.values())


def test_non_finite_hybrid_solution_fails_every_tier_and_stays_finite(reward_config, success_tiers):
    hybrid = make_result(q_solution=np.full(7, np.nan))
    breakdown = score(make_result(), hybrid, reward_config, success_tiers)
    assert breakdown.flags["hybrid_success"] is False
    assert breakdown.flags["hybrid_finite"] is False
    assert np.isfinite(breakdown.total)


def test_non_finite_action_pays_the_maximum_penalty_rather_than_escaping_it(
    reward_config, success_tiers
):
    breakdown = score(
        make_result(), make_result(), reward_config, success_tiers, action=np.full(7, np.nan)
    )
    assert breakdown.flags.get("non_finite_action") is True
    assert np.isfinite(breakdown.total)
    assert breakdown.components["action_penalty"] < 0.0


def test_non_finite_total_raises_instead_of_being_zeroed(reward_config, success_tiers, monkeypatch):
    """A NaN total is a bug and must surface, never be silently replaced by 0."""
    import srpdik.policy.reward as reward_module

    monkeypatch.setattr(reward_module, "_margin_penalty", lambda *a, **k: float("nan"))
    with pytest.raises(RewardError, match="non-finite"):
        score(make_result(), make_result(), reward_config, success_tiers)


def test_unknown_mode_is_rejected(reward_config, success_tiers):
    with pytest.raises(SRPDIKConfigError):
        score(make_result(), make_result(), reward_config, success_tiers, mode="turbo")
