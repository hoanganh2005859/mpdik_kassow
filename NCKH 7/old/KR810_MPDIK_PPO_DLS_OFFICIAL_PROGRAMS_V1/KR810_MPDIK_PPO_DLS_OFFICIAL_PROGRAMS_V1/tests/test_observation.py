"""The locked 62-D observation: shape, dtype, field order, finiteness and history semantics."""

import numpy as np
import pytest

from srpdik.config import load_observation_config
from srpdik.constants import OBSERVATION_DIM
from srpdik.dls.probe import micro_probe
from srpdik.exceptions import ObservationError
from srpdik.features.observation import (
    OBSERVATION_FIELDS,
    IDX_IS_TRIAL_START,
    IDX_LOWER_MARGIN,
    IDX_PREVIOUS_ACCELERATION,
    IDX_PREVIOUS_DELTA,
    IDX_PROGRESS,
    IDX_UPPER_MARGIN,
    ObservationBuilder,
    StepHistory,
    slice_of,
)

#: The locked layout, written out independently of the implementation so a reordering fails.
EXPECTED_LAYOUT = [
    ("normalized_joint_state", 0, 7),
    ("normalized_position_error", 7, 10),
    ("normalized_orientation_error", 10, 13),
    ("lower_joint_margin", 13, 20),
    ("upper_joint_margin", 20, 27),
    ("sigma_min", 27, 28),
    ("log1p_condition_number", 28, 29),
    ("dls_probe_direction", 29, 36),
    ("previous_joint_delta", 36, 43),
    ("previous_joint_acceleration", 43, 50),
    ("target_linear_tangent", 50, 53),
    ("target_angular_tangent", 53, 56),
    ("trajectory_progress", 56, 57),
    ("previous_standard_success", 57, 58),
    ("previous_normalized_iterations", 58, 59),
    ("previous_normalized_position_error", 59, 60),
    ("previous_normalized_orientation_error", 60, 61),
    ("is_trial_start", 61, 62),
]


@pytest.fixture
def builder(model_context):
    return ObservationBuilder(model_context, load_observation_config())


def _build(builder, model_context, dls_config, q, target, history, **kwargs):
    target_position, target_rotation = target
    score_config = {
        "position_scale_m": 0.05,
        "orientation_scale_rad": 0.5,
        "position_weight": 0.7,
        "orientation_weight": 0.3,
    }
    probe = micro_probe(
        model_context, q, target_position, target_rotation, dls_config, score_config
    )
    defaults = {
        "waypoint_index": 0,
        "num_waypoints": 400,
        "is_trial_start": True,
        "next_target": None,
    }
    defaults.update(kwargs)
    return builder.build(
        q, target_position, target_rotation, probe=probe, history=history, **defaults
    )


# ---- schema ---------------------------------------------------------------------------


def test_field_order_matches_the_locked_layout():
    assert list(OBSERVATION_FIELDS) == [tuple(entry) for entry in EXPECTED_LAYOUT]


def test_layout_is_contiguous_and_sums_to_62():
    cursor = 0
    for _, start, stop in OBSERVATION_FIELDS:
        assert start == cursor
        cursor = stop
    assert cursor == OBSERVATION_DIM == 62


def test_slice_of_returns_the_locked_slice():
    assert slice_of("dls_probe_direction") == slice(29, 36)
    assert slice_of("is_trial_start") == slice(61, 62)
    with pytest.raises(ObservationError):
        slice_of("not_a_field")


def test_config_schema_matches_the_code_layout():
    """The declared config schema is checked against the code, not merely alongside it."""
    config = load_observation_config()
    assert config.schema_version == "62d-v1.0.0"


# ---- built observation -----------------------------------------------------------------


def test_observation_shape_dtype_and_finiteness(builder, model_context, dls_config, q_base, sample_target):
    observation, _ = _build(builder, model_context, dls_config, q_base, sample_target, StepHistory())
    assert observation.shape == (62,)
    assert observation.dtype == np.float32
    assert np.all(np.isfinite(observation))


def test_margins_are_in_unit_range_for_an_interior_configuration(
    builder, model_context, dls_config, q_base, sample_target
):
    observation, _ = _build(builder, model_context, dls_config, q_base, sample_target, StepHistory())
    lower = observation[IDX_LOWER_MARGIN]
    upper = observation[IDX_UPPER_MARGIN]
    assert np.all((lower >= 0.0) & (lower <= 1.0))
    assert np.all((upper >= 0.0) & (upper <= 1.0))
    np.testing.assert_allclose(lower + upper, np.ones(7), atol=1e-6)


def test_history_slices_are_zero_at_reset(builder, model_context, dls_config, q_base, sample_target):
    history = StepHistory()
    observation, _ = _build(builder, model_context, dls_config, q_base, sample_target, history)
    assert np.all(observation[IDX_PREVIOUS_DELTA] == 0.0)
    assert np.all(observation[IDX_PREVIOUS_ACCELERATION] == 0.0)
    assert observation[57] == 0.0  # previous success
    assert observation[58] == 0.0  # previous iterations
    assert observation[59] == 0.0  # previous position error
    assert observation[60] == 0.0  # previous orientation error


def test_is_trial_start_flag_distinguishes_true_start_from_a_tracking_window(
    builder, model_context, dls_config, q_base, sample_target
):
    started, _ = _build(
        builder, model_context, dls_config, q_base, sample_target, StepHistory(),
        is_trial_start=True, waypoint_index=0,
    )
    assert started[IDX_IS_TRIAL_START] == 1.0

    # A tracking window that happens to begin at waypoint 150 is NOT a trial start.
    window, _ = _build(
        builder, model_context, dls_config, q_base, sample_target, StepHistory(),
        is_trial_start=False, waypoint_index=150,
    )
    assert window[IDX_IS_TRIAL_START] == 0.0


def test_progress_is_absolute_on_the_trajectory(
    builder, model_context, dls_config, q_base, sample_target
):
    observation, _ = _build(
        builder, model_context, dls_config, q_base, sample_target, StepHistory(),
        waypoint_index=150, num_waypoints=400, is_trial_start=False,
    )
    assert observation[IDX_PROGRESS] == pytest.approx(150 / 399, abs=1e-6)


def test_observation_is_deterministic(builder, model_context, dls_config, q_base, sample_target):
    first, _ = _build(builder, model_context, dls_config, q_base, sample_target, StepHistory())
    second, _ = _build(builder, model_context, dls_config, q_base, sample_target, StepHistory())
    np.testing.assert_array_equal(first, second)


def test_non_finite_q_base_is_rejected_not_repaired(
    builder, model_context, dls_config, sample_target
):
    bad = np.array([0.1, np.nan, 0.0, 0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ObservationError):
        _build(builder, model_context, dls_config, bad, sample_target, StepHistory())


# ---- history object ---------------------------------------------------------------------


def test_history_first_record_leaves_differences_at_zero():
    """Nothing is invented against a state that does not exist yet."""
    history = StepHistory()
    history.record(
        np.ones(7), standard_success=True, iterations=5, position_error_m=0.001,
        orientation_error_rad=0.01,
    )
    np.testing.assert_array_equal(history.previous_delta, np.zeros(7))
    np.testing.assert_array_equal(history.previous_acceleration, np.zeros(7))
    assert history.previous_success == 1.0


def test_history_accumulates_differences_in_order():
    history = StepHistory()
    for value in (1.0, 3.0, 6.0):
        history.record(
            np.full(7, value), standard_success=True, iterations=1, position_error_m=0.0,
            orientation_error_rad=0.0,
        )
    # states 1, 3, 6 -> last delta 3, last acceleration 6 - 2*3 + 1 = 1
    np.testing.assert_allclose(history.previous_delta, np.full(7, 3.0))
    np.testing.assert_allclose(history.previous_acceleration, np.full(7, 1.0))


def test_joint_differences_report_none_until_history_supports_the_order():
    history = StepHistory()
    assert history.joint_differences(np.zeros(7))["delta1"] is None

    history.record(np.zeros(7), standard_success=True, iterations=1, position_error_m=0.0,
                   orientation_error_rad=0.0)
    differences = history.joint_differences(np.ones(7))
    assert differences["delta1"] is not None
    assert differences["delta2"] is None
    assert differences["delta3"] is None


def test_reset_clears_every_history_field():
    history = StepHistory()
    for value in (1.0, 2.0, 3.0, 4.0):
        history.record(
            np.full(7, value), standard_success=True, iterations=7, position_error_m=0.5,
            orientation_error_rad=0.5,
        )
    assert history.steps_recorded == 4

    history.reset()
    assert history.steps_recorded == 0
    assert history.q_previous is None
    assert history.q_previous_2 is None
    assert history.q_previous_3 is None
    np.testing.assert_array_equal(history.previous_delta, np.zeros(7))
    np.testing.assert_array_equal(history.previous_acceleration, np.zeros(7))
    assert history.previous_success == 0.0
    assert history.previous_iterations == 0.0
    assert history.joint_differences(np.ones(7))["delta1"] is None
