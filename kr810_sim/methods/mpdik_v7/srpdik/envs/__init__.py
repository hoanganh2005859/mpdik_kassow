"""Gymnasium environment for KR810-MPDIK-V6-DLS-FIRST-PPO-RESCUE-20D trajectory training on
Dataset V5.

The legacy SR-PPO-DLS environment (``srppo_dls_env``), the V1-V3 per-waypoint PPO-DLS-cycle
environment, V4's one-PPO-decision-per-waypoint environment, and V5's 28-D rescue-context
observation are not part of this package.
"""

from srpdik.envs.mpdik_ppo_dls_env import (
    AttemptOutcome,
    MPDIKTrajectoryEnv,
    execute_rescue_attempt,
    pose_errors_of,
)

__all__ = [
    "AttemptOutcome",
    "MPDIKTrajectoryEnv",
    "execute_rescue_attempt",
    "pose_errors_of",
]
