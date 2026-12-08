"""The locked 18-D MPDIK observation schema (prompt section 5)."""

import numpy as np
import pytest

from srpdik.exceptions import ObservationError
from srpdik.features.mpdik_observation import (
    OBSERVATION_FIELD_NAMES,
    OBSERVATION_FIELDS,
    MPDIKObservationConfig,
    build_mpdik_observation,
    slice_of,
)
from srpdik.mpdik_constants import OBSERVATION_DIM, OBSERVATION_SCHEMA_VERSION


def _obs_config():
    return MPDIKObservationConfig(
        distance_error_scale_m=0.85, orientation_error_scale=2.0, max_target_step=1000
    )


def test_locked_field_order_and_dims():
    assert OBSERVATION_FIELD_NAMES == (
        "normalized_joint_angles",
        "previous_action",
        "normalized_distance_error",
        "normalized_orientation_error",
        "normalized_target_step",
        "is_initial_state",
    )
    assert OBSERVATION_FIELDS[0] == ("normalized_joint_angles", 0, 7)
    assert OBSERVATION_FIELDS[-1] == ("is_initial_state", 17, 18)
    assert slice_of("normalized_distance_error") == slice(14, 15)
    assert OBSERVATION_SCHEMA_VERSION == "mpdik-18d-v1.0.0"
    assert OBSERVATION_DIM == 18


def test_build_observation_shape_dtype_and_finiteness(model_context, q_base):
    observation = build_mpdik_observation(
        model_context,
        q_base,
        np.zeros(7),
        distance_error_m=0.1,
        orientation_error=0.2,
        target_step=5,
        is_initial_state=True,
        config=_obs_config(),
    )
    assert observation.shape == (18,)
    assert observation.dtype == np.float32
    assert np.all(np.isfinite(observation))


def test_joint_angle_normalization_matches_formula(model_context, q_base):
    observation = build_mpdik_observation(
        model_context, q_base, np.zeros(7),
        distance_error_m=0.0, orientation_error=0.0, target_step=0,
        is_initial_state=False, config=_obs_config(),
    )
    lower = model_context.operational_lower_rad
    upper = model_context.operational_upper_rad
    expected = 2.0 * (q_base - lower) / (upper - lower) - 1.0
    np.testing.assert_allclose(observation[0:7], expected, atol=1e-6)


def test_previous_action_field_is_the_previous_action(model_context, q_base):
    previous_action = np.array([0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7])
    observation = build_mpdik_observation(
        model_context, q_base, previous_action,
        distance_error_m=0.0, orientation_error=0.0, target_step=0,
        is_initial_state=False, config=_obs_config(),
    )
    np.testing.assert_allclose(observation[7:14], previous_action, atol=1e-6)


def test_distance_and_orientation_error_normalization(model_context, q_base):
    observation = build_mpdik_observation(
        model_context, q_base, np.zeros(7),
        distance_error_m=0.425, orientation_error=1.0, target_step=0,
        is_initial_state=False, config=_obs_config(),
    )
    assert observation[14] == pytest.approx(0.425 / 0.85, abs=1e-6)
    assert observation[15] == pytest.approx(1.0 / 2.0, abs=1e-6)


def test_target_step_normalization_is_clipped_to_one(model_context, q_base):
    observation = build_mpdik_observation(
        model_context, q_base, np.zeros(7),
        distance_error_m=0.0, orientation_error=0.0, target_step=500,
        is_initial_state=False, config=_obs_config(),
    )
    assert observation[16] == pytest.approx(0.5, abs=1e-6)

    observation_over = build_mpdik_observation(
        model_context, q_base, np.zeros(7),
        distance_error_m=0.0, orientation_error=0.0, target_step=5000,
        is_initial_state=False, config=_obs_config(),
    )
    assert observation_over[16] == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("flag", [True, False])
def test_is_initial_state_flag(model_context, q_base, flag):
    observation = build_mpdik_observation(
        model_context, q_base, np.zeros(7),
        distance_error_m=0.0, orientation_error=0.0, target_step=0,
        is_initial_state=flag, config=_obs_config(),
    )
    assert observation[17] == (1.0 if flag else 0.0)


def test_no_forbidden_fields_present():
    """The 18-D schema never carries target pose, Jacobian, sigma, margins, or a DLS probe."""
    forbidden_names = {
        "target_position",
        "target_quaternion",
        "jacobian",
        "sigma_min",
        "condition_number",
        "lower_joint_margin",
        "upper_joint_margin",
        "dls_probe_direction",
        "q_reference",
        "q_target_reference",
    }
    assert forbidden_names.isdisjoint(OBSERVATION_FIELD_NAMES)


def test_rejects_wrong_shape_q(model_context):
    with pytest.raises(ObservationError):
        build_mpdik_observation(
            model_context, np.zeros(6), np.zeros(7),
            distance_error_m=0.0, orientation_error=0.0, target_step=0,
            is_initial_state=False, config=_obs_config(),
        )


def test_rejects_non_finite_q(model_context):
    q = np.zeros(7)
    q[0] = np.nan
    with pytest.raises(ObservationError):
        build_mpdik_observation(
            model_context, q, np.zeros(7),
            distance_error_m=0.0, orientation_error=0.0, target_step=0,
            is_initial_state=False, config=_obs_config(),
        )
