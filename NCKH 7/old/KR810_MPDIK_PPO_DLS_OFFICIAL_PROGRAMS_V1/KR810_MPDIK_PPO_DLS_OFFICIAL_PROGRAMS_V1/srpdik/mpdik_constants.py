"""Locked constants for the MPDIK-PPO-DLS method (Yu & Tan, Multistep PPO-DLS IK).

Purely additive: nothing here is imported by any SR-PPO-DLS module, and this module never
imports from ``srpdik.constants`` (the SR-PPO 62-D/residual constants), so the two methods can
never be silently mixed by a shared symbol. See ``reports/PAPER_COMPATIBILITY_NOTES.md`` for the
decisions behind the values below that the paper does not fully specify.
"""

METHOD_NAME = "MPDIK-PPO-DLS"
METHOD_VERSION = "0.1.0-mpdik"

#: One PPO action, one absolute 7-joint target. Table in paper section 4 (perception/action).
ACTION_DIM = 7
ACTION_LOW = -1.0
ACTION_HIGH = 1.0
ACTION_SCHEMA_VERSION = "mpdik-absolute7d-v1.0.0"

#: 7 joint angles + 7 previous action + distance error + orientation error + step + initial flag.
OBSERVATION_DIM = 18
OBSERVATION_SCHEMA_VERSION = "mpdik-18d-v1.0.0"

REWARD_SCHEMA_VERSION = "mpdik-paper-reward-v1.0.0"

NUM_JOINTS = 7

#: Design decision (see compatibility notes #6): Algorithm 3 uses 1000 steps/target by default;
#: 2000 is available only via explicit config override, never as the shipped default.
DEFAULT_MAX_MPDIK_STEPS_PER_TARGET = 1000

#: Paper section (reward design) completion thresholds, in the paper's own units.
DISTANCE_ERROR_THRESHOLD_M = 0.0001  # 0.1 mm
ORIENTATION_ERROR_THRESHOLD_DEG = 0.001  # 0.001 degree

#: Observation normalization denominators (paper's perception table).
DISTANCE_ERROR_NORMALIZATION_M = 0.85
ORIENTATION_ERROR_NORMALIZATION = 2.0

#: Target proximity reward initial minima, reset for every new target/waypoint.
INITIAL_MDE_M = 0.85
INITIAL_MOE = 2.0

#: Timeout (budget-exhausted) reward, applied instead of TCR+TPR when a target times out.
TIMEOUT_REWARD = -3.0

#: Default "incomplete" task completion reward. The paper design section allows an ablation of
#: -0.0015, but -0.003 is the shipped default (see compatibility notes).
DEFAULT_INCOMPLETE_TCR = -0.003

#: Recovery policy names for trajectory tracking waypoint failure (paper section on tracking).
RECOVERY_POLICY_LAST_SUCCESSFUL_THEN_TRIAL_INITIAL = "last_successful_then_trial_initial"
KNOWN_RECOVERY_POLICIES = frozenset({RECOVERY_POLICY_LAST_SUCCESSFUL_THEN_TRIAL_INITIAL})

#: Field names that must never reach an MPDIK observation, action target, or reward computation.
#: Mirrors srpdik.constants.FORBIDDEN_FIELD_SUBSTRINGS plus the MPDIK-specific exclusions the
#: prompt calls out explicitly (target pose, quaternion, Jacobian, sigma, margins, DLS probe,
#: q-reference, future joint solution never enter the 18-D schema).
FORBIDDEN_FIELD_SUBSTRINGS = (
    "q_reference",
    "q_target_reference",
    "q_source_reference",
    "reconstruction_error",
    "waypoint_reachable",
)

#: Evaluation mode identifiers (prompt section 12).
EVAL_MODE_PURE_DLS = "pure_dls"
EVAL_MODE_PPO_ONLY = "ppo_only"
EVAL_MODE_MPDIK_UNTRAINED = "mpdik_untrained"
EVAL_MODE_MPDIK_TRAINED = "mpdik_trained"
KNOWN_EVAL_MODES = frozenset(
    {EVAL_MODE_PURE_DLS, EVAL_MODE_PPO_ONLY, EVAL_MODE_MPDIK_UNTRAINED, EVAL_MODE_MPDIK_TRAINED}
)
