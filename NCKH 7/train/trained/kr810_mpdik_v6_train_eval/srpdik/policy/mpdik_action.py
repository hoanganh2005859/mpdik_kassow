"""MPDIK-V6 absolute DLS-seed action mapping (V5 spec section 6).

The affine mapping formula is unchanged from V1-V5:

    q_seed_j = q_min_j + (a_j + 1) / 2 * (q_max_j - q_min_j),  a in [-1, 1]^7

then a final numeric clip into the operational limits. There is no residual seed
(``q_anchor + alpha * action``), no per-joint search-scale schedule, and no safety-filter
accept/fallback step in this mapping -- and no ``alpha`` anywhere in the observation or reward.

What is new in V5 is *how often* this mapping is invoked, not the mapping itself: a waypoint's
mandatory DLS baseline never calls it at all (the baseline is seeded directly from
``q_reference``); only a PPO rescue attempt (opened after a baseline failure) maps one action to
one absolute joint seed, which is handed straight to ``srpdik.dls.solver.solve_dls_until_converged``
as its initial seed for one full solve (up to ``configs/dls_locked.json`` ``max_iterations``).
PPO never scores the mapped vector on its own.

A non-finite action (NaN/Inf) is never silently mapped: :func:`map_action_to_dls_seed` raises
``MPDIKActionError``, and the caller (the MPDIK-V6 rescue env / evaluator) treats that as a
non-finite attempt without losing the trajectory: ``current_q``, MDE/MOE and the candidate pool
are all left untouched, and the reward is computed by ``srpdik.policy.mpdik_reward`` from
``current_q``'s own (already-known-incomplete) errors against the target -- never a fixed
constant such as V5's old ``-5.0`` non-finite-reward, which V6 does not use (V6 prompt section
4.6/9.8).
"""

from dataclasses import dataclass

import numpy as np

from srpdik.exceptions import SRPDIKError
from srpdik.kinematics.joint_limit_utils import clip_to_operational_limits
from srpdik.kinematics.model_loader import ModelContext
from srpdik.mpdik_constants import ACTION_DIM, ACTION_HIGH, ACTION_LOW


class MPDIKActionError(SRPDIKError):
    """Raised when a PPO action cannot be mapped to a DLS seed (wrong shape or non-finite)."""


@dataclass(frozen=True)
class MPDIKActionMapping:
    """Result of mapping one PPO action to an absolute DLS initial seed."""

    raw_action: np.ndarray  # (7,), as received from the policy
    bounded_action: np.ndarray  # (7,), clipped into [-1, 1] before the affine map
    q_seed: np.ndarray  # (7,), radians, clipped into operational limits

    def as_info(self) -> dict:
        return {
            "raw_action": self.raw_action.tolist(),
            "bounded_action": self.bounded_action.tolist(),
            "q_seed": self.q_seed.tolist(),
        }


def map_action_to_dls_seed(
    model_context: ModelContext, action: np.ndarray
) -> MPDIKActionMapping:
    """Map a 7-D PPO action in ``[-1, 1]`` to an absolute DLS initial seed (V5 spec section 6).

    Raises:
        MPDIKActionError: if ``action`` has the wrong shape or contains NaN/Inf. The caller is
            responsible for treating this as a fixed-penalty, non-fatal rescue attempt (never for
            silently substituting a fallback joint vector).
    """
    action_arr = np.asarray(action, dtype=np.float64)
    if action_arr.shape != (ACTION_DIM,):
        raise MPDIKActionError(f"expected action shape ({ACTION_DIM},), got {action_arr.shape}")
    if not np.all(np.isfinite(action_arr)):
        raise MPDIKActionError("action contains non-finite values (NaN or Inf)")

    bounded = np.clip(action_arr, ACTION_LOW, ACTION_HIGH)

    lower = model_context.operational_lower_rad
    upper = model_context.operational_upper_rad
    q_candidate = lower + (bounded + 1.0) / 2.0 * (upper - lower)
    q_seed = clip_to_operational_limits(q_candidate, lower, upper)

    if not np.all(np.isfinite(q_seed)):
        raise MPDIKActionError("mapped DLS seed contains non-finite values")

    return MPDIKActionMapping(
        raw_action=action_arr,
        bounded_action=bounded,
        q_seed=q_seed,
    )
