"""Policy-side logic: residual action mapping, the safety filter, and the paired reward.

None of these modules contain a neural network. They define the contract a PPO policy plugs
into: how a 7-D action in [-1, 1] becomes a seed, when that seed is rejected, and how the
resulting solve is scored against its pure-DLS baseline.
"""

from srpdik.policy.action_projection import ResidualMapping, map_action_to_seed
from srpdik.policy.reward import RewardBreakdown, compute_paired_reward
from srpdik.policy.safety_filter import SafetyDecision, SafetyReason, select_safe_seed

__all__ = [
    "ResidualMapping",
    "RewardBreakdown",
    "SafetyDecision",
    "SafetyReason",
    "compute_paired_reward",
    "map_action_to_seed",
    "select_safe_seed",
]
