"""Absolute joint-target action mapping (prompt section 4)."""

import numpy as np
import pytest

from srpdik.policy.mpdik_action import MPDIKActionError, map_action_to_joint_target


def test_all_minus_one_maps_to_lower_limits(model_context):
    mapping = map_action_to_joint_target(model_context, -np.ones(7))
    np.testing.assert_allclose(mapping.q_target, model_context.operational_lower_rad, atol=1e-12)


def test_all_plus_one_maps_to_upper_limits(model_context):
    mapping = map_action_to_joint_target(model_context, np.ones(7))
    np.testing.assert_allclose(mapping.q_target, model_context.operational_upper_rad, atol=1e-12)


def test_all_zero_maps_to_midpoint(model_context):
    mapping = map_action_to_joint_target(model_context, np.zeros(7))
    midpoint = (model_context.operational_lower_rad + model_context.operational_upper_rad) / 2.0
    np.testing.assert_allclose(mapping.q_target, midpoint, atol=1e-12)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_mapping_always_finite_and_within_limits(model_context, seed):
    rng = np.random.default_rng(seed)
    for _ in range(20):
        action = rng.uniform(-1.0, 1.0, size=7)
        mapping = map_action_to_joint_target(model_context, action)
        assert np.all(np.isfinite(mapping.q_target))
        assert np.all(mapping.q_target >= model_context.operational_lower_rad - 1e-9)
        assert np.all(mapping.q_target <= model_context.operational_upper_rad + 1e-9)


def test_out_of_range_action_is_clipped_before_mapping(model_context):
    mapping = map_action_to_joint_target(model_context, np.full(7, 5.0))
    np.testing.assert_allclose(mapping.q_target, model_context.operational_upper_rad, atol=1e-12)
    mapping = map_action_to_joint_target(model_context, np.full(7, -5.0))
    np.testing.assert_allclose(mapping.q_target, model_context.operational_lower_rad, atol=1e-12)


def test_nan_action_is_rejected(model_context):
    action = np.zeros(7)
    action[3] = np.nan
    with pytest.raises(MPDIKActionError):
        map_action_to_joint_target(model_context, action)


def test_inf_action_is_rejected(model_context):
    action = np.zeros(7)
    action[0] = np.inf
    with pytest.raises(MPDIKActionError):
        map_action_to_joint_target(model_context, action)


def test_wrong_shape_action_is_rejected(model_context):
    with pytest.raises(MPDIKActionError):
        map_action_to_joint_target(model_context, np.zeros(6))
    with pytest.raises(MPDIKActionError):
        map_action_to_joint_target(model_context, np.zeros(8))
