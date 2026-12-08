"""MPDIK-V6 policy-side logic: the absolute DLS-seed action mapping and the V3/paper TCR+TPR
reward.

Neither module contains a neural network. They define the contract the PPO policy plugs into:
how a 7-D action in [-1, 1] becomes an initial DLS seed for one PPO rescue attempt, and how that
one full DLS solve is scored (V6 spec section 9).

This package deliberately does NOT contain the legacy SR-PPO residual mapping
(``action_projection``), the safety filter, the paired baseline reward, or V5's rescue-only
progress/precision/continuity/duplicate-action reward -- none of them is part of MPDIK-V6.
"""

from srpdik.policy.mpdik_action import (
    MPDIKActionError,
    MPDIKActionMapping,
    map_action_to_dls_seed,
)
from srpdik.policy.mpdik_reward import (
    MPDIKRewardBreakdown,
    compute_mpdik_reward,
    error_final,
    is_target_complete,
    new_target_minima,
    orientation_error_from_rotations,
    orientation_error_from_theta_rad,
    target_proximity_reward,
    task_completion_reward,
    update_minima,
)

__all__ = [
    "MPDIKActionError",
    "MPDIKActionMapping",
    "MPDIKRewardBreakdown",
    "compute_mpdik_reward",
    "error_final",
    "is_target_complete",
    "map_action_to_dls_seed",
    "new_target_minima",
    "orientation_error_from_rotations",
    "orientation_error_from_theta_rad",
    "target_proximity_reward",
    "task_completion_reward",
    "update_minima",
]
