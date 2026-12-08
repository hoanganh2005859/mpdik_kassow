"""Locked constants for KR810-MPDIK-V6-DLS-FIRST-PPO-RESCUE-20D -- kr810_mpdik_v6.

V6 keeps V5's DLS-first, multi-attempt PPO-seeded full-DLS rescue pipeline:

    1. Every waypoint always runs one full DLS baseline solve first, seeded from the waypoint's
       starting seed (``q_waypoint_start``, i.e. the previous waypoint's *selected* solution, or
       ``q_initial`` at waypoint 0 of a trial).
    2. If the baseline succeeds, its solution is kept. PPO is never called and no PPO timestep is
       consumed for that waypoint. The failed baseline's own joint result (if any) is never used.
    3. Only a baseline *failure* opens a PPO rescue: up to 1000 attempts, each exactly one
       absolute-joint PPO seed plus one full DLS solve (<= 300 iterations). Rescue's first
       observation is built from ``q_waypoint_start``; after each finite rescue failure,
       ``q_current`` is updated to that attempt's own ``result.q_solution`` to build the next
       observation. Each individual DLS solve starts from the absolute seed PPO just produced for
       that attempt -- never from ``q_waypoint_start`` itself and never from the failed baseline.
       Rescue stops the instant a PPO-seeded solve succeeds.
    4. If the baseline and all 1000 rescue attempts fail, the best finite *rescue* candidate seen
       (by the V6 spec section 7 ranking key, computed only from each attempt's final
       ``q_solution`` -- never a ``q_best_iterate``, never the baseline) becomes the waypoint's
       selected solution; if no rescue attempt ever produced a finite result, the waypoint keeps
       ``q_waypoint_start`` unchanged. Either way the trajectory always continues to all 200
       waypoints, and the waypoint is marked failed.

What changed from V5 is the observation and the reward:

    - Observation is now 20-D (V6 spec section 5): the 28-D V5 observation's
      ``previous_ppo_action`` (7) and ``attempt_progress`` (1) fields are removed entirely, with
      no reintroduction under another name.
    - Reward is now the paper's ``TCR + TPR`` formula (``srpdik.policy.mpdik_reward``): same
      coefficients and formula as ``kr810_mpdik_v3``, executed by a refactored V6 module (not a
      byte-identical file copy), replacing V5's progress/precision/continuity/duplicate-action
      rescue reward.
    - The rescue candidate pool now ranks each attempt's final ``q_solution`` by
      ``max(normalized_position, normalized_orientation)`` then their sum then attempt index
      (V6 spec section 7) -- not V5's log-compressed combined-normalized-error / continuity-
      penalty / joint-limit-margin key.

The DLS formulation, its adaptive damping, and the two completion thresholds (0.0001 m / 0.1 deg,
both required, compared with ``<=``) are the same single source of truth as V1-V5
(``configs/standard.json`` / ``configs/dls_locked.json``) -- V6 does not change them, add a second
tier, or expose a way to loosen them.
"""

from srpdik.dls.locked_config import verify_standard_config

#: Loaded and verified once at import time. A malformed or drifted configs/standard.json fails
#: the whole package at import, not silently at first use.
_STANDARD = verify_standard_config()

METHOD_NAME = "KR810-MPDIK-V6-DLS-FIRST-PPO-RESCUE-20D"
METHOD_VERSION = "6.0.0-mpdik-v6-dls-first-rescue-20d"
METHOD_FULL_NAME = "DLS-First Multi-Attempt PPO-Seeded Full-DLS Rescue, 20-D Target-Aware Observation"

#: One PPO action is one absolute 7-joint DLS *seed* (identical affine mapping to V1-V5; see
#: srpdik.policy.mpdik_action). There is no residual seed and no alpha/search-scale schedule.
ACTION_DIM = 7
ACTION_LOW = -1.0
ACTION_HIGH = 1.0
ACTION_SCHEMA_VERSION = "mpdik-v6-absolute-seed7d-v1.0.0"

#: normalized_current_q(7) + signed_position_error_world(3) + signed_orientation_error_world(3)
#: + normalized_target_position(3) + canonical_target_quaternion_wxyz(4) = 20. V5's
#: previous_ppo_action(7) and attempt_progress(1) fields are removed, not renamed.
OBSERVATION_DIM = 20
OBSERVATION_SCHEMA_VERSION = "kr810_mpdik_v6_target_aware_20d"

#: V6 reuses the V3 / "paper" TCR+TPR reward formula unchanged (V6 spec section 9), applied only
#: to PPO rescue attempts. Baseline-success waypoints never produce a PPO reward or transition.
REWARD_SCHEMA_VERSION = "kr810_mpdik_v6_paper_tcr_tpr_reward_v1.0.0"

NUM_JOINTS = 7

#: The one and only success standard, read from configs/standard.json. Never redefined here.
STANDARD_NAME = str(_STANDARD["name"])
DISTANCE_ERROR_THRESHOLD_M = float(_STANDARD["position_threshold_m"])
ORIENTATION_ERROR_THRESHOLD_DEG = float(_STANDARD["orientation_threshold_deg"])

#: Fixed normalization scales for the 20-D target-aware observation (V6 spec section 5).
#: Deliberately NOT derived from dataset mean/std -- a fixed physical scale avoids data leakage.
POSITION_ERROR_SCALE_M = 0.85
TARGET_POSITION_SCALE_M = 0.85
#: Orientation error is normalized by pi (radians) for the *observation* signed-error field: the
#: maximum possible SO(3) geodesic angle.
ORIENTATION_ERROR_NORMALIZATION_RAD = 3.14159265358979323846

#: Combined-normalized-error orientation denominator, in *degrees* -- used only by
#: ``srpdik.mpdik_error_metrics`` (the DLS solver's internal best-internal-iterate tracking,
#: ``DLSResult.q_best_iterate``/``best_combined_normalized_error``). V6's own rescue candidate
#: ranking (``srpdik.mpdik_candidate_ranking``) never reads this constant or ``q_best_iterate`` --
#: it ranks each attempt's own final ``q_solution`` by a separate, simpler formula (V6 spec
#: section 7). Kept only so the unmodified DLS solver module still imports cleanly.
COMBINED_ERROR_ORIENTATION_SCALE_DEG = 180.0

#: DLS full-solve iteration budget -- identical to the locked V1-V5 DLS ``max_iterations``. Used
#: for both the mandatory baseline solve and every PPO-seeded rescue solve.
DLS_MAX_ITERATIONS = 300

#: V6 spec section 6.1: a failed waypoint gets at most this many PPO rescue attempts, 1..1000.
MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT = 1000

#: V6 spec section 3: training timestep accounting. One PPO timestep == one PPO absolute joint
#: seed + one full DLS solve (never one waypoint -- baseline-success waypoints consume none).
TOTAL_TIMESTEPS_REQUESTED = 400000
CHECKPOINT_INTERVAL_TIMESTEPS = 51200
ROLLOUT_SIZE = 2048  # n_envs(4) * n_steps(512)
EXPECTED_ACTUAL_TOTAL_TIMESTEPS = 401408  # ceil(400000 / 2048) * 2048

#: Paper / V3 TCR+TPR reward constants (V6 spec section 9 / 11.3). Locked; not retunable from a
#: CLI flag. Byte-identical values to kr810_mpdik_v3's configs/mpdik_reward_standard.json.
DEFAULT_INCOMPLETE_TCR = -0.003
TIMEOUT_REWARD = -3.0
SUCCESS_BASE = 3.0
SUCCESS_SCALE = 1.0e6
REGRESSION_DAMPING = 0.25
ORIENTATION_WEIGHT = 0.425
PROXIMITY_DIVISOR = 10.0
INITIAL_MDE_M = 0.85
INITIAL_MOE = 2.0

#: V6 spec section 8/9: on an unresolved waypoint, the best finite rescue candidate (by the V6
#: spec section 7 ranking key) is propagated; with no finite rescue candidate at all, the
#: waypoint's own starting seed (``q_waypoint_start``) is kept unchanged. There is no "last
#: successful waypoint" fallback and no rollback to any earlier waypoint.
RECOVERY_POLICY_BEST_FINITE_RESCUE_PROPAGATION = "dls_first_ppo_rescue_best_finite_result_propagation"
KNOWN_RECOVERY_POLICIES = frozenset({RECOVERY_POLICY_BEST_FINITE_RESCUE_PROPAGATION})

#: Dataset V5 shape facts, asserted by the loader rather than assumed by callers. Dataset V5
#: itself is unmodified from V1-V5 and is never re-generated or resampled by this package -- its
#: own version tag ("v5.0.0") names the frozen dataset build, not the MPDIK method version.
NUM_TRIALS = 630
WAYPOINTS_PER_TRIAL = 200
TOTAL_WAYPOINTS = NUM_TRIALS * WAYPOINTS_PER_TRIAL
QUATERNION_CONVENTION = "wxyz"

#: Field names that must never reach an MPDIK observation, action target, or reward computation
#: as a *reconstruction shortcut* (e.g. reading back a ground-truth solution). ``q_reference`` /
#: ``current_q`` is deliberately NOT in this list: it is a first-class, documented state/
#: observation quantity (the waypoint's starting seed, or the last rescue attempt's own finite
#: result), not a forbidden leakage channel.
FORBIDDEN_FIELD_SUBSTRINGS = (
    "q_target_reference",
    "q_source_reference",
    "reconstruction_error",
    "waypoint_reachable",
    "ground_truth_q",
)
