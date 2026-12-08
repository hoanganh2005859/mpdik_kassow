"""MPDIK absolute joint-target action mapping (paper section 4, "New joint angles = Action").

Unlike the legacy SR-PPO-DLS residual-seed mapping (``srpdik.policy.action_projection``), the
MPDIK action is the *entire* next joint configuration, not a small correction on top of a seed:

    q_ppo_j = q_min_j + (a_j + 1) / 2 * (q_max_j - q_min_j),  a in [-1, 1]^7

then a final numeric clip into the operational limits. There is no ``beta``, no per-joint cap, no
residual projection, and no safety-filter accept/fallback step in this path (prompt section 4).

A non-finite action (NaN/Inf) is never silently mapped: :func:`map_action_to_joint_target` raises
``MPDIKActionError`` and the caller (the MPDIK env) turns that into a fatal, truncated step --
exactly as a non-finite DLS state is fatal to a locked-DLS episode.
"""

from dataclasses import dataclass

import numpy as np

from srpdik.exceptions import SRPDIKError
from srpdik.kinematics.joint_limit_utils import clip_to_operational_limits
from srpdik.kinematics.model_loader import ModelContext
from srpdik.mpdik_constants import ACTION_DIM, ACTION_HIGH, ACTION_LOW


class MPDIKActionError(SRPDIKError):
    """Raised when a PPO action cannot be mapped to a joint target (wrong shape or non-finite)."""


@dataclass(frozen=True)
class MPDIKActionMapping:
    """Result of mapping one PPO action to an absolute joint target."""

    raw_action: np.ndarray  # (7,), as received from the policy
    bounded_action: np.ndarray  # (7,), clipped into [-1, 1] before the affine map
    q_target: np.ndarray  # (7,), radians, clipped into operational limits

    def as_info(self) -> dict:
        return {
            "raw_action": self.raw_action.tolist(),
            "bounded_action": self.bounded_action.tolist(),
            "q_target": self.q_target.tolist(),
        }


def map_action_to_joint_target(
    model_context: ModelContext, action: np.ndarray
) -> MPDIKActionMapping:
    """Map a 7-D PPO action in ``[-1, 1]`` to an absolute joint target (paper eq., section 4).

    Raises:
        MPDIKActionError: if ``action`` has the wrong shape or contains NaN/Inf. The caller is
            responsible for treating this as a fatal step (never for silently substituting a
            fallback joint vector).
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
    q_target = clip_to_operational_limits(q_candidate, lower, upper)

    if not np.all(np.isfinite(q_target)):
        raise MPDIKActionError("mapped joint target contains non-finite values")

    return MPDIKActionMapping(
        raw_action=action_arr,
        bounded_action=bounded,
        q_target=q_target,
    )
