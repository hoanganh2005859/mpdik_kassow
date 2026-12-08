"""MPDIK paper reward: Reward = TCR + TPR (prompt section 7), with concrete numeric cases."""

import math

import numpy as np
import pytest

from srpdik.kinematics.rotation_utils import so3_exp
from srpdik.policy.mpdik_reward import (
    DET,
    ET,
    OET,
    compute_mpdik_reward,
    error_final,
    is_target_complete,
    new_target_minima,
    orientation_error_from_rotations,
    target_proximity_reward,
    task_completion_reward,
    update_minima,
)


def test_locked_thresholds():
    assert DET == pytest.approx(0.0001)
    oet_angle_rad = math.radians(0.001)
    assert OET == pytest.approx(1.0 - math.cos(oet_angle_rad / 2.0))
    assert ET == pytest.approx(DET * (1.0 + OET) + OET)


def test_new_target_minima_matches_paper_init():
    mde, moe = new_target_minima()
    assert mde == 0.85
    assert moe == 2.0


# ---- target proximity: error decreasing -> positive reward, full magnitude -----------------


def test_proximity_reward_positive_when_error_decreases():
    result = target_proximity_reward(mde_prev=0.5, moe_prev=1.0, distance_error_m=0.3, orientation_error=0.5)
    assert result.dpr == pytest.approx(0.5 - 0.3)
    assert result.opr == pytest.approx(1.0 - 0.5)
    assert result.dpr > 0.0
    assert result.opr > 0.0
    assert result.tpr == pytest.approx((result.dpr + 0.425 * result.opr) / 10.0)


# ---- target proximity: error increasing -> negative reward damped by 0.25 ------------------


def test_proximity_reward_negative_and_damped_when_error_increases():
    result = target_proximity_reward(mde_prev=0.3, moe_prev=0.5, distance_error_m=0.5, orientation_error=0.9)
    assert result.dpr == pytest.approx(0.25 * (0.3 - 0.5))
    assert result.opr == pytest.approx(0.25 * (0.5 - 0.9))
    assert result.dpr < 0.0
    assert result.opr < 0.0


def test_proximity_reward_zero_when_error_unchanged():
    result = target_proximity_reward(mde_prev=0.4, moe_prev=0.6, distance_error_m=0.4, orientation_error=0.6)
    assert result.dpr == 0.0
    assert result.opr == 0.0
    assert result.tpr == 0.0


def test_update_minima_takes_the_minimum():
    mde_next, moe_next = update_minima(0.5, 1.0, 0.3, 1.2)
    assert mde_next == pytest.approx(0.3)
    assert moe_next == pytest.approx(1.0)


# ---- task completion reward -----------------------------------------------------------------


def test_tcr_incomplete_is_default_negative_small():
    tcr = task_completion_reward(done=False, ef=0.5)
    assert tcr == pytest.approx(-0.003)


def test_tcr_incomplete_ablation_value_supported():
    tcr = task_completion_reward(done=False, ef=0.5, incomplete_value=-0.0015)
    assert tcr == pytest.approx(-0.0015)


def test_tcr_done_matches_formula():
    ef = 0.00002
    tcr = task_completion_reward(done=True, ef=ef)
    assert tcr == pytest.approx(3.0 + (ET - ef) * 1.0e6)


def test_error_final_formula():
    de, oe = 0.01, 0.02
    assert error_final(de, oe) == pytest.approx(de * (1.0 + oe) + oe)


def test_is_target_complete_requires_both_conditions():
    assert is_target_complete(DET, 0.001) is True
    assert is_target_complete(DET * 2, 0.001) is False
    assert is_target_complete(DET, 0.002) is False
    # EF <= ET alone must never substitute for the simultaneous condition.
    ef = error_final(DET, OET)
    assert ef <= ET
    assert is_target_complete(DET * 2, 0.5) is False


# ---- full compute_mpdik_reward: done / not-done / timeout ------------------------------------


def test_compute_reward_not_done():
    breakdown = compute_mpdik_reward(
        distance_error_m=0.01, orientation_error=0.1, theta_deg=1.0,
        mde_prev=0.85, moe_prev=2.0, timed_out=False,
    )
    assert breakdown.done is False
    assert breakdown.tcr == pytest.approx(-0.003)
    assert breakdown.total == pytest.approx(breakdown.tcr + breakdown.tpr)


def test_compute_reward_done():
    de, oe, theta_deg = DET / 2.0, OET / 2.0, 0.0005
    breakdown = compute_mpdik_reward(
        distance_error_m=de, orientation_error=oe, theta_deg=theta_deg,
        mde_prev=0.85, moe_prev=2.0, timed_out=False,
    )
    assert breakdown.done is True
    ef = error_final(de, oe)
    assert breakdown.tcr == pytest.approx(3.0 + (ET - ef) * 1.0e6)
    assert breakdown.total == pytest.approx(breakdown.tcr + breakdown.tpr)


def test_compute_reward_timeout_forces_minus_three():
    breakdown = compute_mpdik_reward(
        distance_error_m=0.5, orientation_error=1.0, theta_deg=30.0,
        mde_prev=0.1, moe_prev=0.1, timed_out=True,
    )
    assert breakdown.done is False
    assert breakdown.timed_out is True
    assert breakdown.total == pytest.approx(-3.0)


def test_timeout_does_not_override_a_successful_final_step():
    """If the target completes on the same step the budget is exhausted, it is a success."""
    de, oe, theta_deg = DET / 2.0, OET / 2.0, 0.0005
    breakdown = compute_mpdik_reward(
        distance_error_m=de, orientation_error=oe, theta_deg=theta_deg,
        mde_prev=0.85, moe_prev=2.0, timed_out=True,
    )
    assert breakdown.done is True
    assert breakdown.timed_out is False
    assert breakdown.total != pytest.approx(-3.0)


# ---- orientation error: no NaN near theta=0 or theta=pi --------------------------------------


@pytest.mark.parametrize("angle_rad", [0.0, 1e-9, 1e-6, math.pi - 1e-6, math.pi - 1e-9, math.pi])
def test_orientation_error_finite_near_zero_and_pi(angle_rad):
    axis = np.array([1.0, 0.0, 0.0])
    R_target = np.eye(3)
    R_current = so3_exp(axis * angle_rad)
    oe, theta_rad, theta_deg = orientation_error_from_rotations(R_target, R_current)
    assert np.isfinite(oe)
    assert np.isfinite(theta_rad)
    assert np.isfinite(theta_deg)
    assert 0.0 <= oe <= 1.0 + 1e-9
    assert theta_rad == pytest.approx(angle_rad, abs=1e-5)
