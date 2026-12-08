"""One env.step() == one PPO-DLS cycle, in the locked order (prompt section 8)."""

import numpy as np
import pytest

from srpdik.dls.locked_config import load_locked_dls_config
from srpdik.envs.mpdik_ppo_dls_env import run_mpdik_cycle
from srpdik.kinematics.forward_kinematics import forward_kinematics
from srpdik.kinematics.joint_limit_utils import normalize_joint_vector


def _action_for(model_context, q):
    lower = model_context.operational_lower_rad
    upper = model_context.operational_upper_rad
    return normalize_joint_vector(q, lower, upper)


def test_dls_is_skipped_when_ppo_action_already_reaches_target(model_context, dls_config):
    q_target = np.array([0.10, -0.20, 0.15, 0.05, -0.10, 0.20, 0.00])
    fk = forward_kinematics(model_context, q_target)
    action = _action_for(model_context, q_target)

    result = run_mpdik_cycle(
        model_context, dls_config,
        q_before=np.zeros(7), action=action,
        target_position=fk.position, target_rotation=fk.rotation_matrix,
        mde_prev=0.85, moe_prev=2.0, target_step=0,
        max_mpdik_steps_per_target=1000, incomplete_tcr=-0.003,
    )
    assert result.ppo_only_success is True
    assert result.dls_executed is False
    assert result.dls_step_failure_reason is None
    np.testing.assert_allclose(result.q_after_dls, result.q_after_ppo)
    np.testing.assert_allclose(result.q_after_ppo, q_target, atol=1e-6)


def test_dls_runs_exactly_once_when_ppo_does_not_reach_target(model_context, dls_config, sample_target):
    target_position, target_rotation = sample_target
    action = np.array([-0.3, 0.2, -0.1, 0.4, -0.2, 0.1, 0.0])

    result = run_mpdik_cycle(
        model_context, dls_config,
        q_before=np.zeros(7), action=action,
        target_position=target_position, target_rotation=target_rotation,
        mde_prev=0.85, moe_prev=2.0, target_step=0,
        max_mpdik_steps_per_target=1000, incomplete_tcr=-0.003,
    )
    assert result.ppo_only_success is False
    assert result.dls_executed is True
    # The DLS step must have moved the state at least once (unless it failed ordinarily).
    if result.dls_step_failure_reason is None:
        assert not np.allclose(result.q_after_dls, result.q_after_ppo)


def test_cycle_calls_ppo_mapping_before_dls_ordering_is_reflected_in_q_chain(model_context, dls_config, sample_target):
    """q_before -> q_after_ppo (absolute map) -> q_after_dls (>= 0 DLS updates), never reordered."""
    target_position, target_rotation = sample_target
    q_before = np.array([0.05, -0.05, 0.05, -0.05, 0.05, -0.05, 0.05])
    action = np.array([0.1, -0.1, 0.1, -0.1, 0.1, -0.1, 0.1])

    result = run_mpdik_cycle(
        model_context, dls_config,
        q_before=q_before, action=action,
        target_position=target_position, target_rotation=target_rotation,
        mde_prev=0.85, moe_prev=2.0, target_step=0,
        max_mpdik_steps_per_target=1000, incomplete_tcr=-0.003,
    )
    lower = model_context.operational_lower_rad
    upper = model_context.operational_upper_rad
    expected_q_after_ppo = lower + (np.clip(action, -1.0, 1.0) + 1.0) / 2.0 * (upper - lower)
    np.testing.assert_allclose(result.q_after_ppo, expected_q_after_ppo, atol=1e-9)
    assert not np.allclose(result.q_after_ppo, q_before)


def test_reward_is_computed_after_the_full_cycle_not_after_ppo_alone(model_context, dls_config, sample_target):
    target_position, target_rotation = sample_target
    action = np.array([-0.3, 0.2, -0.1, 0.4, -0.2, 0.1, 0.0])
    result = run_mpdik_cycle(
        model_context, dls_config,
        q_before=np.zeros(7), action=action,
        target_position=target_position, target_rotation=target_rotation,
        mde_prev=0.85, moe_prev=2.0, target_step=0,
        max_mpdik_steps_per_target=1000, incomplete_tcr=-0.003,
    )
    # The reward's EF/TCR/DPR/OPR must be computed from the *final* (post-DLS) errors, not the
    # PPO-only errors.
    from srpdik.policy.mpdik_reward import error_final

    assert result.reward.ef == pytest.approx(error_final(result.de_final, result.oe_final))


def test_solve_dls_until_converged_is_never_called_inside_one_cycle(monkeypatch, model_context, dls_config, sample_target):
    """A training step must call dls_single_update at most once, never the full iterative solve."""
    import srpdik.envs.mpdik_ppo_dls_env as env_module

    called = {"count": 0}

    def _boom(*args, **kwargs):
        called["count"] += 1
        raise AssertionError("solve_dls_until_converged must not be called inside a training step")

    monkeypatch.setattr(env_module, "solve_dls_until_converged", _boom)

    target_position, target_rotation = sample_target
    action = np.array([-0.3, 0.2, -0.1, 0.4, -0.2, 0.1, 0.0])
    env_module.run_mpdik_cycle(
        model_context, dls_config,
        q_before=np.zeros(7), action=action,
        target_position=target_position, target_rotation=target_rotation,
        mde_prev=0.85, moe_prev=2.0, target_step=0,
        max_mpdik_steps_per_target=1000, incomplete_tcr=-0.003,
    )
    assert called["count"] == 0
