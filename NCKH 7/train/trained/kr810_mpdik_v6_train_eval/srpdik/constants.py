"""Locked, project-wide constants for the SR-PPO-DLS method.

Values here reflect design decisions locked by the updated design document
(SRPPO_DLS_KR810_COMPLETE_DESIGN_UPDATED_2026-07-29). This module implements no
solver/env/training behavior itself.
"""

METHOD_NAME = "srpdik"
METHOD_VERSION = "0.2.0-core"

#: The one official locked DLS candidate this method is built on top of (never retuned).
OFFICIAL_DLS_CANDIDATE_ID = "cand_D_pure_dls"

#: Design section 8: the observation is exactly 62-D (61-D all-waypoint schema + is_trial_start).
OBSERVATION_DIM = 62
OBSERVATION_SCHEMA_VERSION = "62d-v1.0.0"

#: Design section 9: bounded residual seed correction, one scalar per joint.
ACTION_DIM = 7
ACTION_SCHEMA_VERSION = "residual7d-v1.0.0"

NUM_JOINTS = 7

#: Design section 7: a single shared policy conditioned on an explicit mode flag.
MODE_INITIALIZATION = "initialization"
MODE_TRACKING = "tracking"
KNOWN_MODES = frozenset({MODE_INITIALIZATION, MODE_TRACKING})

SPLIT_DEVELOPMENT = "development"
SPLIT_VALIDATION = "validation"
SPLIT_FROZEN_TEST = "frozen_test"
KNOWN_SPLITS = frozenset({SPLIT_DEVELOPMENT, SPLIT_VALIDATION, SPLIT_FROZEN_TEST})

#: Dataset v2.0.0 shape facts, asserted by the loader rather than assumed by callers.
DATASET_VERSION = "2.0.0"
WAYPOINTS_PER_TRAJECTORY = 400
TRAJECTORIES_TOTAL = 210
TRIAL_DIFFICULTIES = ("easy", "medium", "hard")

CONFIG_FILENAMES = (
    "base.json",
    "robot.json",
    "dls_locked.json",
    "observation.json",
    "action.json",
    "safety.json",
    "reward.json",
    "smoke_env.json",
)

#: Field names that must never reach an observation, an action target, or a PPO/DLS seed.
#: Design section 8.3 ("Chong leakage").
FORBIDDEN_FIELD_SUBSTRINGS = (
    "q_reference",
    "q_target_reference",
    "q_source_reference",
    "reconstruction_error",
    "waypoint_reachable",
)
