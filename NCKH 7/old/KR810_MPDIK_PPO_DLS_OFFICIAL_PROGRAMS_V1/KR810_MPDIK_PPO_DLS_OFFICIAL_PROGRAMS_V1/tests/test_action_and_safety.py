"""Residual action mapping, zero-action identity, and the safety filter truth table."""

import numpy as np
import pytest

from srpdik.config import load_action_config, load_safety_config
from srpdik.constants import MODE_INITIALIZATION, MODE_TRACKING
from srpdik.dls.solver import solve_dls_until_converged
from srpdik.policy.action_projection import map_action_to_seed
from srpdik.policy.safety_filter import SafetyReason, select_safe_seed


@pytest.fixture(scope="module")
def action_config():
    return load_action_config()


@pytest.fixture(scope="module")
def safety_config():
    return load_safety_config()


def _decide(model_context, dls_config, safety_config, action_config, q, action, mode, target):
    mapping = map_action_to_seed(model_context, q, action, mode, action_config)
    target_position, target_rotation = target
    return mapping, select_safe_seed(
        model_context, mapping, target_position, target_rotation, dls_config, safety_config
    )


# ---- action space / mapping ---------------------------------------------------------


def test_action_space_is_the_locked_box(dataset_root):
    from srpdik.envs import SRPPODLSEnv

    env = SRPPODLSEnv(dataset_root, config_name="smoke_env.json")
    assert env.action_space.shape == (7,)
    assert env.action_space.dtype == np.float32
    assert np.all(env.action_space.low == -1.0)
    assert np.all(env.action_space.high == 1.0)


def test_beta_init_is_greater_than_beta_track(action_config):
    assert action_config.beta_for(MODE_INITIALIZATION) > action_config.beta_for(MODE_TRACKING)


def test_initialization_scale_produces_a_larger_residual_than_tracking(
    model_context, action_config, q_base
):
    action = np.full(7, 0.5)
    init = map_action_to_seed(model_context, q_base, action, MODE_INITIALIZATION, action_config)
    track = map_action_to_seed(model_context, q_base, action, MODE_TRACKING, action_config)
    assert init.residual_norm > track.residual_norm


def test_residual_follows_the_locked_formula(model_context, action_config, q_base):
    action = np.array([0.1, -0.2, 0.05, 0.0, 0.15, -0.1, 0.05])
    mapping = map_action_to_seed(model_context, q_base, action, MODE_TRACKING, action_config)
    expected = action_config.beta_for(MODE_TRACKING) * model_context.joint_range * action
    expected = np.clip(expected, -action_config.cap_for(MODE_TRACKING), action_config.cap_for(MODE_TRACKING))
    np.testing.assert_allclose(mapping.delta_q, expected, rtol=0, atol=0)


def test_out_of_range_action_is_clipped_before_scaling(model_context, action_config, q_base):
    huge = map_action_to_seed(model_context, q_base, np.full(7, 50.0), MODE_TRACKING, action_config)
    unit = map_action_to_seed(model_context, q_base, np.ones(7), MODE_TRACKING, action_config)
    np.testing.assert_allclose(huge.delta_q, unit.delta_q, rtol=0, atol=0)


def test_per_joint_cap_bounds_the_residual(model_context, action_config, q_base):
    mapping = map_action_to_seed(model_context, q_base, np.ones(7), MODE_INITIALIZATION, action_config)
    assert np.all(np.abs(mapping.delta_q) <= action_config.cap_for(MODE_INITIALIZATION) + 1e-12)


def test_projection_never_exceeds_hard_operational_limits(model_context, action_config):
    """Even from a base sitting exactly on a bound, the projected seed stays in range."""
    q_at_limit = model_context.operational_upper_rad.copy()
    mapping = map_action_to_seed(
        model_context, q_at_limit, np.ones(7), MODE_INITIALIZATION, action_config
    )
    assert np.all(mapping.q_projected <= model_context.operational_upper_rad + 1e-12)
    assert np.all(mapping.q_projected >= model_context.operational_lower_rad - 1e-12)


# ---- zero-action identity -------------------------------------------------------------


@pytest.mark.parametrize("mode", [MODE_INITIALIZATION, MODE_TRACKING])
def test_zero_action_gives_exact_identity(model_context, action_config, q_base, mode):
    mapping = map_action_to_seed(model_context, q_base, np.zeros(7), mode, action_config)
    np.testing.assert_array_equal(mapping.delta_q, np.zeros(7))
    np.testing.assert_array_equal(mapping.q_candidate, q_base)
    np.testing.assert_array_equal(mapping.q_projected, q_base)
    assert mapping.projection_distance == 0.0


def test_zero_action_identity_holds_at_a_near_limit_base(model_context, action_config):
    """Design section 9.1: projection must not displace a zero-action seed toward an interior
    margin, or "no intervention" stops being the baseline."""
    q_near_limit = model_context.operational_upper_rad - 1e-9
    mapping = map_action_to_seed(
        model_context, q_near_limit, np.zeros(7), MODE_TRACKING, action_config
    )
    np.testing.assert_array_equal(mapping.q_projected, q_near_limit)
    assert mapping.projection_distance == 0.0


def test_zero_action_seed_reproduces_pure_dls_exactly(
    model_context, dls_config, safety_config, action_config, q_base, sample_target
):
    mapping, decision = _decide(
        model_context, dls_config, safety_config, action_config, q_base, np.zeros(7),
        MODE_TRACKING, sample_target,
    )
    np.testing.assert_array_equal(decision.q_seed, q_base)

    target_position, target_rotation = sample_target
    hybrid = solve_dls_until_converged(
        model_context, decision.q_seed, target_position, target_rotation, dls_config
    )
    pure = solve_dls_until_converged(
        model_context, q_base, target_position, target_rotation, dls_config
    )
    assert hybrid.success == pure.success
    assert hybrid.iterations == pure.iterations
    np.testing.assert_allclose(hybrid.q_solution, pure.q_solution, rtol=0, atol=0)


# ---- safety filter truth table ----------------------------------------------------------


def test_valid_small_proposal_is_accepted(
    model_context, dls_config, safety_config, action_config, q_base, sample_target
):
    _, decision = _decide(
        model_context, dls_config, safety_config, action_config, q_base,
        np.full(7, 0.05), MODE_TRACKING, sample_target,
    )
    assert decision.accepted
    assert decision.reason == SafetyReason.ACCEPTED
    assert not decision.fallback_used
    assert decision.seed_displacement > 0.0
    np.testing.assert_array_equal(decision.q_seed, decision.q_projected)


def test_non_finite_action_is_rejected(
    model_context, dls_config, safety_config, action_config, q_base, sample_target
):
    action = np.array([0.1, np.nan, 0.0, 0.0, 0.0, 0.0, 0.0])
    _, decision = _decide(
        model_context, dls_config, safety_config, action_config, q_base, action,
        MODE_TRACKING, sample_target,
    )
    assert not decision.accepted
    assert decision.reason == SafetyReason.NON_FINITE_ACTION


def test_infinite_action_is_rejected(
    model_context, dls_config, safety_config, action_config, q_base, sample_target
):
    action = np.array([0.0, 0.0, np.inf, 0.0, 0.0, 0.0, 0.0])
    _, decision = _decide(
        model_context, dls_config, safety_config, action_config, q_base, action,
        MODE_TRACKING, sample_target,
    )
    assert not decision.accepted
    assert decision.reason in {SafetyReason.NON_FINITE_ACTION, SafetyReason.NON_FINITE_CANDIDATE}


def test_excessive_projection_is_rejected(
    model_context, dls_config, safety_config, action_config, sample_target
):
    """A base already outside the operational range forces a large projection displacement."""
    q_far_outside = model_context.operational_upper_rad + 5.0
    mapping = map_action_to_seed(
        model_context, q_far_outside, np.ones(7), MODE_TRACKING, action_config
    )
    assert mapping.projection_distance > safety_config.projection_cap_rad[MODE_TRACKING]
    target_position, target_rotation = sample_target
    decision = select_safe_seed(
        model_context, mapping, target_position, target_rotation, dls_config, safety_config
    )
    assert not decision.accepted
    assert decision.reason == SafetyReason.EXCESSIVE_PROJECTION


def test_joint_margin_floor_is_enforced(
    model_context, dls_config, safety_config, action_config, sample_target
):
    """A proposal that walks a comfortable base onto a joint bound is rejected."""
    q_start = model_context.operational_upper_rad - 0.001
    action = np.ones(7)
    _, decision = _decide(
        model_context, dls_config, safety_config, action_config, q_start, action,
        MODE_INITIALIZATION, sample_target,
    )
    assert not decision.accepted
    assert decision.reason in {
        SafetyReason.JOINT_MARGIN,
        SafetyReason.MARGIN_DEGRADATION,
        SafetyReason.EXCESSIVE_PROJECTION,
    }


def test_fallback_seed_is_exactly_q_base(
    model_context, dls_config, safety_config, action_config, q_base, sample_target
):
    action = np.array([np.nan] * 7)
    _, decision = _decide(
        model_context, dls_config, safety_config, action_config, q_base, action,
        MODE_TRACKING, sample_target,
    )
    assert decision.fallback_used
    np.testing.assert_array_equal(decision.q_seed, q_base)
    assert decision.seed_displacement == 0.0


def test_every_reason_is_in_the_locked_reason_set(
    model_context, dls_config, safety_config, action_config, q_base, sample_target
):
    for action in (np.zeros(7), np.full(7, 0.05), np.full(7, np.nan), np.full(7, 1.0)):
        for mode in (MODE_INITIALIZATION, MODE_TRACKING):
            _, decision = _decide(
                model_context, dls_config, safety_config, action_config, q_base, action,
                mode, sample_target,
            )
            assert decision.reason in SafetyReason.ALL
            assert decision.accepted == (decision.reason == SafetyReason.ACCEPTED)
            assert decision.fallback_used != decision.accepted


def test_probe_gate_uses_the_mode_specific_tolerance(safety_config):
    """tau_init > tau_track: an initialization proposal may be briefly worse to change basin."""
    assert safety_config.tau[MODE_INITIALIZATION] > safety_config.tau[MODE_TRACKING]


def test_decision_record_is_fully_populated(
    model_context, dls_config, safety_config, action_config, q_base, sample_target
):
    _, decision = _decide(
        model_context, dls_config, safety_config, action_config, q_base, np.full(7, 0.05),
        MODE_TRACKING, sample_target,
    )
    info = decision.as_info()
    for key in (
        "accepted", "fallback_used", "reason", "projection_distance", "base_probe_score",
        "proposal_probe_score", "base_margin", "proposal_margin", "base_sigma_min",
        "proposal_sigma_min",
    ):
        assert key in info
    for field_name in ("q_base", "q_candidate", "q_projected", "q_seed"):
        assert getattr(decision, field_name).shape == (7,)
