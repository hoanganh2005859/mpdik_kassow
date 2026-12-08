"""Regression: the ported kinematics/DLS must reproduce the mpdik_kassow source implementation.

The fixture in ``tests/fixtures/dls_reference.json`` was recorded by running the *source* repo's
``kinematics/`` modules under the locked ``cand_D_pure_dls`` parameters. If a change to this
project's port moves any of these numbers, the port -- not the fixture -- is wrong.
"""

import numpy as np
import pytest

from srpdik.dls.probe import micro_probe
from srpdik.dls.solver import DLSFailureReason, dls_single_update, solve_dls_until_converged
from srpdik.kinematics.forward_kinematics import forward_kinematics
from srpdik.kinematics.jacobian import (
    finite_difference_jacobian_world,
    geometric_jacobian_world,
    jacobian_relative_error,
)

#: The port is the same float64 code path, so agreement should be near machine precision.
ABS_TOL = 1e-9
REL_TOL = 1e-9


def test_locked_config_matches_recorded_config(dls_config, dls_reference):
    assert dls_config == dls_reference["dls_config"]


def test_model_loads_with_seven_dof(model_context):
    assert model_context.nq == 7
    assert model_context.nv == 7
    assert model_context.joint_names == tuple(f"joint_{i}" for i in range(1, 8))
    assert model_context.ee_site_name == "ee_site"


def test_forward_kinematics_matches_reference(model_context, dls_reference):
    for case in dls_reference["cases"]:
        fk = forward_kinematics(model_context, np.array(case["q_initial"]))
        assert np.all(np.isfinite(fk.position))
        assert np.all(np.isfinite(fk.rotation_matrix))
        np.testing.assert_allclose(
            fk.position, case["fk_position"], rtol=REL_TOL, atol=ABS_TOL,
            err_msg=f"FK position drift in {case['case_id']}",
        )
        # q and -q are the same rotation; compare with the sign ambiguity removed.
        got = np.array(fk.quaternion_wxyz)
        want = np.array(case["fk_quaternion_wxyz"])
        if float(np.dot(got, want)) < 0.0:
            got = -got
        np.testing.assert_allclose(got, want, rtol=REL_TOL, atol=ABS_TOL)


def test_jacobian_shape_and_reference_norm(model_context, dls_reference):
    for case in dls_reference["cases"]:
        J = geometric_jacobian_world(model_context, np.array(case["q_initial"]))
        assert J.shape == (6, 7)
        assert np.all(np.isfinite(J))
        assert float(np.linalg.norm(J, ord="fro")) == pytest.approx(
            case["jacobian_frobenius_norm"], rel=REL_TOL, abs=ABS_TOL
        )


def test_analytic_jacobian_agrees_with_finite_difference(model_context, q_base):
    J = geometric_jacobian_world(model_context, q_base)
    J_fd = finite_difference_jacobian_world(model_context, q_base)
    assert jacobian_relative_error(J, J_fd) < 1e-5


def test_single_update_matches_reference(model_context, dls_config, dls_reference):
    for case in dls_reference["cases"]:
        step = dls_single_update(
            model_context,
            np.array(case["q_initial"]),
            np.array(case["target_position"]),
            np.array(case["target_rotation"]),
            dls_config,
        )
        want = case["single_update"]
        assert step.failure_reason == want["failure_reason"], case["case_id"]
        np.testing.assert_allclose(step.q_next, want["q_next"], rtol=REL_TOL, atol=ABS_TOL)
        np.testing.assert_allclose(step.delta_q, want["delta_q"], rtol=REL_TOL, atol=ABS_TOL)
        assert step.sigma_min == pytest.approx(want["sigma_min"], rel=1e-9, abs=1e-12)
        assert step.damping == pytest.approx(want["damping"], rel=1e-9, abs=1e-12)


def test_full_solve_matches_reference(model_context, dls_config, dls_reference):
    """The strongest gate: identical convergence path, iteration count and final solution."""
    for case in dls_reference["cases"]:
        result = solve_dls_until_converged(
            model_context,
            np.array(case["q_initial"]),
            np.array(case["target_position"]),
            np.array(case["target_rotation"]),
            dls_config,
        )
        want = case["full_solve"]
        cid = case["case_id"]
        assert result.success == want["success"], cid
        assert result.iterations == want["iterations"], cid
        assert result.failure_reason == want["failure_reason"], cid
        np.testing.assert_allclose(
            result.q_solution, want["q_solution"], rtol=REL_TOL, atol=ABS_TOL,
            err_msg=f"solution drift in {cid}",
        )
        assert result.position_error_m == pytest.approx(
            want["position_error_m"], rel=1e-9, abs=1e-12
        )
        assert result.orientation_error_deg == pytest.approx(
            want["orientation_error_deg"], rel=1e-9, abs=1e-12
        )
        assert result.minimum_joint_limit_margin == pytest.approx(
            want["minimum_joint_limit_margin"], rel=1e-9, abs=1e-12
        )


def test_reference_covers_success_and_ordinary_failures(dls_reference):
    """Guard the fixture itself: a regression suite of only-successes proves little."""
    reasons = {c["full_solve"]["failure_reason"] for c in dls_reference["cases"]}
    assert None in reasons, "fixture has no successful solves"
    assert reasons & DLSFailureReason.ORDINARY, "fixture has no ordinary DLS failures"


def test_ordinary_dls_failure_returns_finite_solution(model_context, dls_config, dls_reference):
    """Design section 12.3: an ordinary failure is a recorded outcome, never a fatal condition."""
    failing = [c for c in dls_reference["cases"] if c["full_solve"]["failure_reason"] is not None]
    assert failing, "fixture must contain at least one failing case"
    for case in failing:
        result = solve_dls_until_converged(
            model_context,
            np.array(case["q_initial"]),
            np.array(case["target_position"]),
            np.array(case["target_rotation"]),
            dls_config,
        )
        assert result.failure_reason in DLSFailureReason.ALL
        assert result.is_finite(), f"{case['case_id']} returned a non-finite partial solution"
        assert np.isfinite(result.position_error_m)
        assert np.isfinite(result.orientation_error_deg)


def test_micro_probe_does_not_mutate_solver_state(
    model_context, dls_config, q_base, sample_target
):
    """A probe must be observationally invisible to a subsequent full solve."""
    target_position, target_rotation = sample_target
    score_config = {
        "position_scale_m": 0.05,
        "orientation_scale_rad": 0.5,
        "position_weight": 0.7,
        "orientation_weight": 0.3,
    }

    before = solve_dls_until_converged(
        model_context, q_base, target_position, target_rotation, dls_config
    )
    for _ in range(3):
        probe = micro_probe(
            model_context, q_base, target_position, target_rotation, dls_config, score_config
        )
        assert probe.valid
        assert np.all(np.isfinite(probe.q_after))
    after = solve_dls_until_converged(
        model_context, q_base, target_position, target_rotation, dls_config
    )

    assert before.iterations == after.iterations
    np.testing.assert_allclose(before.q_solution, after.q_solution, rtol=0, atol=0)


def test_probe_first_step_equals_solver_first_step(
    model_context, dls_config, q_base, sample_target
):
    """The probe must use the locked math, not a re-derived approximation of it."""
    target_position, target_rotation = sample_target
    score_config = {
        "position_scale_m": 0.05,
        "orientation_scale_rad": 0.5,
        "position_weight": 0.7,
        "orientation_weight": 0.3,
    }
    probe = micro_probe(
        model_context, q_base, target_position, target_rotation, dls_config, score_config
    )
    step = dls_single_update(model_context, q_base, target_position, target_rotation, dls_config)
    np.testing.assert_allclose(probe.q_after, step.q_next, rtol=0, atol=0)
    np.testing.assert_allclose(probe.delta_q, step.delta_q, rtol=0, atol=0)
