"""MPDIK-V7 policy-side logic: the absolute DLS-seed action mapping and the V7 bounded/normalized
reward.

Neither module contains a neural network. They define the contract the PPO policy plugs into:
how a 7-D action in [-1, 1] becomes an initial DLS seed for one PPO rescue attempt (unchanged from
V6), and how that one full DLS solve is scored (V7 spec section 4 -- reward-only revision of V6).

This package deliberately does NOT contain the legacy SR-PPO residual mapping
(``action_projection``), the safety filter, V5's rescue-only progress/precision/continuity/
duplicate-action reward, or V6's unbounded paper TCR+TPR reward -- none of them is part of
MPDIK-V7.
"""

from srpdik.policy.mpdik_action import (
    MPDIKActionError,
    MPDIKActionMapping,
    map_action_to_dls_seed,
)
from srpdik.policy.mpdik_reward import (
    MPDIKRewardBreakdown,
    MPDIKRewardError,
    attempt_reward,
    compute_mpdik_reward,
    continuity_metric_of,
    continuity_reward,
    initial_best_errors,
    is_target_complete,
    normalized_orientation_error,
    normalized_position_error,
    target_progress_reward,
    task_completion_reward,
    update_best_errors,
)

__all__ = [
    "MPDIKActionError",
    "MPDIKActionMapping",
    "MPDIKRewardBreakdown",
    "MPDIKRewardError",
    "attempt_reward",
    "compute_mpdik_reward",
    "continuity_metric_of",
    "continuity_reward",
    "initial_best_errors",
    "is_target_complete",
    "map_action_to_dls_seed",
    "normalized_orientation_error",
    "normalized_position_error",
    "target_progress_reward",
    "task_completion_reward",
    "update_best_errors",
]
