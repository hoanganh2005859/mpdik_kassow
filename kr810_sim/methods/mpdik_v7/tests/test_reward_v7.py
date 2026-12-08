"""V7 reward tests (V7 spec section 13, Tests 1-4, 9-28)."""

import inspect
import math

import numpy as np
import pytest

from srpdik.mpdik_constants import (
    ACTION_DIM,
    CONTINUITY_CLIP,
    CONTINUITY_WEIGHT,
    DISTANCE_ERROR_THRESHOLD_M,
    DLS_MAX_ITERATIONS,
    INCOMPLETE_ATTEMPT_PENALTY,
    MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT,
    OBSERVATION_DIM,
    ORIENTATION_ERROR_THRESHOLD_DEG,
    ORIENTATION_PROGRESS_WEIGHT,
    POSITION_PROGRESS_WEIGHT,
    PROGRESS_CLIP,
    REGRESSION_DAMPING,
    SUCCESS_BASE,
    SUCCESS_PRECISION_BONUS,
    TIMEOUT_REWARD,
)
from srpdik.policy import mpdik_reward
from srpdik.policy.mpdik_reward import (
    MPDIKRewardError,
    compute_mpdik_reward,
    continuity_metric_of,
    initial_best_errors,
    is_target_complete,
    normalized_orientation_error,
    normalized_position_error,
    target_progress_reward,
)

_LOWER = -np.ones(7)
_UPPER = np.ones(7)


def _reward(**kwargs):
    defaults = dict(
        best_ep=2.0, best_eo=2.0,
        q_eval=np.zeros(7), q_waypoint_start=np.zeros(7),
        joint_lower=_LOWER, joint_upper=_UPPER,
        timed_out=False,
    )
    defaults.update(kwargs)
    return compute_mpdik_reward(**defaults)


# --- Test 1/2/3/4: unchanged invariants (observation/action/DLS/threshold) --------------------


def test_observation_still_20d():
    assert OBSERVATION_DIM == 20


def test_action_still_7d_absolute_seed():
    assert ACTION_DIM == 7
    from srpdik.mpdik_constants import ACTION_SCHEMA_VERSION

    assert ACTION_SCHEMA_VERSION == "mpdik-v6-absolute-seed7d-v1.0.0"


def test_dls_max_iterations_still_300():
    assert DLS_MAX_ITERATIONS == 300


def test_success_threshold_still_01mm_01deg():
    assert DISTANCE_ERROR_THRESHOLD_M == 0.0001
    assert ORIENTATION_ERROR_THRESHOLD_DEG == 0.1
    assert is_target_complete(0.0001, 0.1) is True
    assert is_target_complete(0.00011, 0.1) is False
    assert is_target_complete(0.0001, 0.11) is False
    assert is_target_complete(float("nan"), 0.05) is False


# --- Test 8: max attempts is still 1000 --------------------------------------------------------


def test_max_ppo_attempts_still_1000():
    assert MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT == 1000


# --- Test 9/10/11: V7 does not use V6's fixed anchors or unbounded success scale --------------


def test_v7_constants_module_has_no_v6_only_names():
    """Test 9/10/11: INITIAL_MDE_M / INITIAL_MOE / SUCCESS_SCALE must not exist at all in the V7
    constants module -- not merely unused, genuinely absent.
    """
    import srpdik.mpdik_constants as constants_module

    for name in ("INITIAL_MDE_M", "INITIAL_MOE", "SUCCESS_SCALE", "ORIENTATION_WEIGHT", "PROXIMITY_DIVISOR"):
        assert not hasattr(constants_module, name), f"{name} must not exist in V7 constants"


def test_v7_does_not_use_initial_mde_085_or_initial_moe_2():
    """Test 9/10: the TPR anchor is derived at runtime, never defaulted to 0.85 / 2.0."""
    # best_ep/best_eo start at whatever initial_best_errors computes; a rescue that starts with
    # a much smaller error than 0.85 m / 2.0 (impossible under V6's fixed anchor, since the
    # anchor was always >= the very first attempt's error) must still show POSITIVE progress
    # credit is possible immediately -- proving the anchor is not fixed at 0.85/2.0.
    best_ep, best_eo = initial_best_errors(ep_start=0.05, eo_start=0.05, ep_baseline=0.06, eo_baseline=0.06)
    assert best_ep == pytest.approx(0.05)
    assert best_eo == pytest.approx(0.05)
    assert best_ep != 0.85
    assert best_eo != 2.0


def test_v7_does_not_use_success_scale_1e6():
    """Test 11: a success reward's TCR component must land in [5.0, 7.0], never scale by 1e6."""
    breakdown = _reward(distance_error_m=1e-9, orientation_error_deg=1e-9)
    assert breakdown.tcr_bounded <= 7.0 + 1e-9
    assert breakdown.tcr_bounded < 1000  # sanity: nowhere near a 1e6-scaled value


# --- Test 12: equal progress weighting ----------------------------------------------------------


def test_position_orientation_progress_weight_equal():
    assert POSITION_PROGRESS_WEIGHT == ORIENTATION_PROGRESS_WEIGHT == 1.0


# --- Test 13/14: TPR shaping ---------------------------------------------------------------------


def test_tpr_positive_when_error_decreases():
    progress = target_progress_reward(best_ep=2.0, best_eo=2.0, ep=1.0, eo=1.0)
    assert progress.tpr_position > 0.0
    assert progress.tpr_orientation > 0.0


def test_tpr_damped_by_regression_factor_when_error_increases():
    progress = target_progress_reward(best_ep=0.5, best_eo=0.5, ep=1.0, eo=1.0)
    # progress_p = (0.5 - 1.0) / max(0.5, 1.0) = -0.5 -> shape = 0.25 * -0.5 = -0.125
    assert progress.position_progress == pytest.approx(-0.5)
    assert progress.tpr_position == pytest.approx(REGRESSION_DAMPING * -0.5)
    assert progress.tpr_orientation == pytest.approx(REGRESSION_DAMPING * -0.5)


# --- Test 15/16: bounded ranges -----------------------------------------------------------------


@pytest.mark.parametrize("best_ep,best_eo,ep,eo", [
    (2.0, 2.0, 0.0, 0.0), (0.1, 0.1, 5.0, 5.0), (10.0, 0.01, 0.0, 100.0), (1.0, 1.0, 1.0, 1.0),
])
def test_tpr_normalized_always_in_bounds(best_ep, best_eo, ep, eo):
    progress = target_progress_reward(best_ep=best_ep, best_eo=best_eo, ep=ep, eo=eo)
    assert -0.5 - 1e-9 <= progress.tpr_normalized <= 2.0 + 1e-9


@pytest.mark.parametrize("de,theta_deg", [
    (0.0001, 0.1), (0.0, 0.0), (0.00005, 0.05), (1e-12, 1e-12),
])
def test_success_tcr_always_in_5_to_7(de, theta_deg):
    breakdown = _reward(distance_error_m=de, orientation_error_deg=theta_deg)
    assert breakdown.done is True
    assert 5.0 - 1e-9 <= breakdown.tcr_bounded <= 7.0 + 1e-9


# --- Test 17/18: TCR at the boundary and near zero error ---------------------------------------


def test_tcr_at_exact_threshold_approx_5():
    breakdown = _reward(distance_error_m=DISTANCE_ERROR_THRESHOLD_M, orientation_error_deg=ORIENTATION_ERROR_THRESHOLD_DEG)
    assert breakdown.done is True
    assert breakdown.tcr_bounded == pytest.approx(5.0, abs=1e-9)


def test_tcr_near_zero_error_approx_7():
    breakdown = _reward(distance_error_m=1e-12, orientation_error_deg=1e-12)
    assert breakdown.done is True
    assert breakdown.tcr_bounded == pytest.approx(7.0, abs=1e-6)


# --- Test 19/20: r_attempt --------------------------------------------------------------------


def test_r_attempt_is_minus_0003_when_not_success():
    breakdown = _reward(distance_error_m=0.01, orientation_error_deg=5.0)
    assert breakdown.done is False
    assert breakdown.r_attempt == pytest.approx(INCOMPLETE_ATTEMPT_PENALTY) == pytest.approx(-0.003)


def test_r_attempt_is_zero_when_success():
    breakdown = _reward(distance_error_m=1e-9, orientation_error_deg=1e-9)
    assert breakdown.done is True
    assert breakdown.r_attempt == 0.0


# --- Test 21/22/23: continuity -------------------------------------------------------------------


def test_continuity_zero_when_q_eval_equals_q_waypoint_start():
    metric = continuity_metric_of(np.zeros(7), np.zeros(7), _LOWER, _UPPER)
    assert metric == 0.0
    breakdown = _reward(distance_error_m=0.01, orientation_error_deg=5.0, q_eval=np.zeros(7), q_waypoint_start=np.zeros(7))
    assert breakdown.r_continuity == 0.0


def test_r_continuity_never_below_minus_02():
    for _ in range(50):
        q_eval = np.random.uniform(-1.0, 1.0, size=7)
        q_start = np.random.uniform(-1.0, 1.0, size=7)
        metric = continuity_metric_of(q_eval, q_start, _LOWER, _UPPER)
        r_cont = -CONTINUITY_WEIGHT * metric
        assert r_cont >= -CONTINUITY_WEIGHT - 1e-9
        assert r_cont >= -0.2 - 1e-9


def test_large_joint_jump_penalized_more_than_small_jump():
    small_jump = continuity_metric_of(np.full(7, 0.01), np.zeros(7), _LOWER, _UPPER)
    large_jump = continuity_metric_of(np.full(7, 0.5), np.zeros(7), _LOWER, _UPPER)
    assert large_jump > small_jump
    r_small = -CONTINUITY_WEIGHT * small_jump
    r_large = -CONTINUITY_WEIGHT * large_jump
    assert r_large < r_small  # more negative == stronger penalty


def test_continuity_metric_clipped_to_continuity_clip():
    metric = continuity_metric_of(np.full(7, 100.0), np.zeros(7), _LOWER, _UPPER)
    assert metric == pytest.approx(CONTINUITY_CLIP)


# --- Test 24/25: timeout ---------------------------------------------------------------------


def test_timeout_at_final_attempt_failure_forces_minus_3():
    breakdown = _reward(distance_error_m=0.01, orientation_error_deg=5.0, timed_out=True)
    assert breakdown.done is False
    assert breakdown.timed_out is True
    assert breakdown.total == pytest.approx(TIMEOUT_REWARD) == pytest.approx(-3.0)


def test_attempt_1000_success_not_overridden_by_timeout():
    breakdown = _reward(distance_error_m=1e-9, orientation_error_deg=1e-9, timed_out=True)
    assert breakdown.done is True
    assert breakdown.timed_out is False
    assert breakdown.total != pytest.approx(-3.0)
    assert breakdown.total == pytest.approx(
        breakdown.tcr_bounded + breakdown.tpr_normalized + breakdown.r_attempt + breakdown.r_continuity
    )


# --- Test 26: non-finite handling never produces NaN/Inf ---------------------------------------


def test_non_finite_inputs_raise_instead_of_propagating_nan():
    with pytest.raises(MPDIKRewardError):
        compute_mpdik_reward(
            distance_error_m=float("nan"), orientation_error_deg=0.1,
            best_ep=1.0, best_eo=1.0, q_eval=np.zeros(7), q_waypoint_start=np.zeros(7),
            joint_lower=_LOWER, joint_upper=_UPPER, timed_out=False,
        )
    with pytest.raises(MPDIKRewardError):
        compute_mpdik_reward(
            distance_error_m=0.001, orientation_error_deg=float("inf"),
            best_ep=1.0, best_eo=1.0, q_eval=np.zeros(7), q_waypoint_start=np.zeros(7),
            joint_lower=_LOWER, joint_upper=_UPPER, timed_out=False,
        )


def test_every_reward_term_finite_over_random_finite_inputs():
    rng = np.random.default_rng(11)
    for _ in range(200):
        de = float(rng.uniform(0.0, 1.0))
        theta = float(rng.uniform(0.0, 180.0))
        best_ep = float(rng.uniform(0.0, 5.0))
        best_eo = float(rng.uniform(0.0, 5.0))
        q_eval = rng.uniform(-1.0, 1.0, size=7)
        q_start = rng.uniform(-1.0, 1.0, size=7)
        breakdown = compute_mpdik_reward(
            distance_error_m=de, orientation_error_deg=theta,
            best_ep=best_ep, best_eo=best_eo, q_eval=q_eval, q_waypoint_start=q_start,
            joint_lower=_LOWER, joint_upper=_UPPER, timed_out=bool(rng.integers(0, 2)),
        )
        assert math.isfinite(breakdown.total)
        assert math.isfinite(breakdown.tcr_bounded)
        assert math.isfinite(breakdown.tpr_normalized)
        assert math.isfinite(breakdown.r_attempt)
        assert math.isfinite(breakdown.r_continuity)


# --- Test 27: RMSE is never read by the reward module -------------------------------------------


def test_reward_module_never_reads_rmse():
    # The module's own docstrings explain (in prose) that RMSE is an evaluation-only aggregate
    # never read here -- so this checks the *code* (no import, no identifier), not the prose.
    assert not any("rmse" in name.lower() for name in dir(mpdik_reward))
    signature = inspect.signature(compute_mpdik_reward)
    assert not any("rmse" in name.lower() for name in signature.parameters)
    tree_names = [
        node.id for node in __import__("ast").walk(
            __import__("ast").parse(inspect.getsource(mpdik_reward))
        )
        if isinstance(node, __import__("ast").Name)
    ]
    assert not any("rmse" in name.lower() for name in tree_names)


# --- Test 28: r_late does not exist in runtime reward --------------------------------------------


def test_r_late_does_not_exist_in_runtime_reward():
    assert not any("late" in name.lower() for name in dir(mpdik_reward))
    assert not hasattr(mpdik_reward, "r_late")

    import srpdik.mpdik_constants as constants_module

    # REWARD_USES_LATE_PENALTY is a documentation-only flag recording that V7 does NOT use one
    # (V7 spec section 4.5/4.8) -- its existence is expected; its value must be False.
    assert constants_module.REWARD_USES_LATE_PENALTY is False
    other_late_names = [
        name for name in dir(constants_module)
        if "late" in name.lower() and name != "REWARD_USES_LATE_PENALTY"
    ]
    assert not other_late_names, other_late_names


def test_normalized_error_helpers():
    assert normalized_position_error(DISTANCE_ERROR_THRESHOLD_M) == pytest.approx(1.0)
    assert normalized_orientation_error(ORIENTATION_ERROR_THRESHOLD_DEG) == pytest.approx(1.0)


def test_initial_best_errors_falls_back_to_start_when_baseline_non_finite():
    best_ep, best_eo = initial_best_errors(
        ep_start=0.3, eo_start=0.4, ep_baseline=float("inf"), eo_baseline=float("nan"),
    )
    assert best_ep == pytest.approx(0.3)
    assert best_eo == pytest.approx(0.4)
