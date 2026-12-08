"""Locked constants for KR810-MPDIK-V7-REWARD-ONLY-DLS-FIRST-PPO-RESCUE-20D -- kr810_mpdik_v7.

V7 is a **reward-only** revision of V6 (``kr810_mpdik_v6``). Every algorithmic invariant V6 locked
stays locked in V7, byte-for-byte the same value:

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
       (by the V6/V7 spec section 7 ranking key, computed only from each attempt's final
       ``q_solution`` -- never a ``q_best_iterate``, never the baseline) becomes the waypoint's
       selected solution; if no rescue attempt ever produced a finite result, the waypoint keeps
       ``q_waypoint_start`` unchanged. Either way the trajectory always continues to all 200
       waypoints, and the waypoint is marked failed.

What changed from V6 to V7 is **only the reward**:

    - V6's paper ``TCR + TPR`` formula (unbounded success term, ``success_scale=1e6``,
      ``orientation_weight=0.425``, fixed ``MDE=0.85``/``MOE=2.0`` initial minima) is replaced by
      V7's bounded, normalized ``TCR_bounded + TPR_normalized + r_attempt + r_continuity`` formula
      (``srpdik.policy.mpdik_reward``): errors normalized by the same success thresholds, success
      reward bounded to ``[5.0, 7.0]``, position/orientation weighted equally, TPR anchor
      (``best_ep``/``best_eo``) initialized from the *actual* pre-rescue state
      (``q_waypoint_start`` and the failed baseline), and a new bounded continuity term
      ``r_continuity`` that penalizes a large joint-space jump over one rescue attempt's full DLS
      solve. RMSE is never read by the reward, and there is no late/duplicate-action penalty.
    - Observation (20-D), action (7-D absolute DLS seed), the DLS solver, the rescue candidate
      pool ranking, the failure-propagation policy, PPO hyperparameters, and the deterministic
      trial scheduler are all unchanged from V6, in both formula and value.

The DLS formulation, its adaptive damping, and the two completion thresholds (0.0001 m / 0.1 deg,
both required, compared with ``<=``) are the same single source of truth as V1-V6
(``configs/standard.json`` / ``configs/dls_locked.json``) -- V7 does not change them, add a second
tier, or expose a way to loosen them.
"""

from srpdik.dls.locked_config import verify_standard_config

#: Loaded and verified once at import time. A malformed or drifted configs/standard.json fails
#: the whole package at import, not silently at first use.
_STANDARD = verify_standard_config()

METHOD_NAME = "KR810-MPDIK-V7-REWARD-ONLY-DLS-FIRST-PPO-RESCUE-20D"
METHOD_VERSION = "7.0.0-mpdik-v7-reward-only-20d"
METHOD_FULL_NAME = (
    "DLS-First Multi-Attempt PPO-Seeded Full-DLS Rescue, 20-D Target-Aware Observation, "
    "Reward-Only Revision of V6"
)

#: One PPO action is one absolute 7-joint DLS *seed* (identical affine mapping to V1-V6; see
#: srpdik.policy.mpdik_action). There is no residual seed and no alpha/search-scale schedule.
#: UNCHANGED from V6 -- V7 is reward-only.
ACTION_DIM = 7
ACTION_LOW = -1.0
ACTION_HIGH = 1.0
ACTION_SCHEMA_VERSION = "mpdik-v6-absolute-seed7d-v1.0.0"

#: normalized_current_q(7) + signed_position_error_world(3) + signed_orientation_error_world(3)
#: + normalized_target_position(3) + canonical_target_quaternion_wxyz(4) = 20. UNCHANGED from V6
#: -- byte/semantic-equivalent; V7 touches nothing about the observation.
OBSERVATION_DIM = 20
OBSERVATION_SCHEMA_VERSION = "kr810_mpdik_v6_target_aware_20d"

#: V7's own reward schema: bounded, normalized TCR+TPR+r_attempt+r_continuity, replacing V6's
#: unbounded paper TCR+TPR formula. Applied only to PPO rescue attempts, same as V6; a
#: baseline-success waypoint never produces a PPO reward or a PPO transition.
REWARD_SCHEMA_VERSION = "kr810_mpdik_v7_bounded_normalized_reward_v1.0.0"

NUM_JOINTS = 7

#: The one and only success standard, read from configs/standard.json. Never redefined here.
#: UNCHANGED from V1-V6.
STANDARD_NAME = str(_STANDARD["name"])
DISTANCE_ERROR_THRESHOLD_M = float(_STANDARD["position_threshold_m"])
ORIENTATION_ERROR_THRESHOLD_DEG = float(_STANDARD["orientation_threshold_deg"])

#: Fixed normalization scales for the 20-D target-aware observation (V6 spec section 5). UNCHANGED
#: from V6 -- deliberately NOT derived from dataset mean/std, and NOT reused by the V7 reward
#: (the reward normalizes by DISTANCE_ERROR_THRESHOLD_M / ORIENTATION_ERROR_THRESHOLD_DEG instead,
#: never by these observation-only scales).
POSITION_ERROR_SCALE_M = 0.85
TARGET_POSITION_SCALE_M = 0.85
#: Orientation error is normalized by pi (radians) for the *observation* signed-error field: the
#: maximum possible SO(3) geodesic angle.
ORIENTATION_ERROR_NORMALIZATION_RAD = 3.14159265358979323846

#: Combined-normalized-error orientation denominator, in *degrees* -- used only by
#: ``srpdik.mpdik_error_metrics`` (the DLS solver's internal best-internal-iterate tracking,
#: ``DLSResult.q_best_iterate``/``best_combined_normalized_error``). Neither V6's nor V7's own
#: rescue candidate ranking (``srpdik.mpdik_candidate_ranking``) reads this constant or
#: ``q_best_iterate`` -- it ranks each attempt's own final ``q_solution`` by a separate, simpler
#: formula (V6/V7 spec section 7). Kept only so the unmodified DLS solver module still imports
#: cleanly. UNCHANGED from V6.
COMBINED_ERROR_ORIENTATION_SCALE_DEG = 180.0

#: DLS full-solve iteration budget -- identical to the locked V1-V6 DLS ``max_iterations``. Used
#: for both the mandatory baseline solve and every PPO-seeded rescue solve. UNCHANGED from V6.
DLS_MAX_ITERATIONS = 300

#: V6/V7 spec section 6.1: a failed waypoint gets at most this many PPO rescue attempts, 1..1000.
#: UNCHANGED from V6.
MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT = 1000

#: V6/V7 spec section 3: training timestep accounting. One PPO timestep == one PPO absolute joint
#: seed + one full DLS solve (never one waypoint -- baseline-success waypoints consume none).
#: UNCHANGED from V6: V7 keeps the same default total_timesteps so a V6-vs-V7 comparison isolates
#: the reward's effect only.
TOTAL_TIMESTEPS_REQUESTED = 400000
CHECKPOINT_INTERVAL_TIMESTEPS = 51200
ROLLOUT_SIZE = 2048  # n_envs(4) * n_steps(512)
EXPECTED_ACTUAL_TOTAL_TIMESTEPS = 401408  # ceil(400000 / 2048) * 2048

# ---------------------------------------------------------------------------------------------
# V7 reward constants (V7 spec section 4 / 5). This block replaces V6's paper TCR+TPR constants
# (DEFAULT_INCOMPLETE_TCR/SUCCESS_BASE=3.0/SUCCESS_SCALE=1e6/ORIENTATION_WEIGHT=0.425/
# PROXIMITY_DIVISOR=10.0/INITIAL_MDE_M=0.85/INITIAL_MOE=2.0) entirely; none of those V6 values or
# names are read by the runtime reward path any more (see REWARD_V7.md for the full rationale).
# ---------------------------------------------------------------------------------------------

#: TCR_bounded = SUCCESS_BASE + SUCCESS_PRECISION_BONUS * (1 - clip(E, 0, 1)) on success, else 0.0.
#: Bounded to [SUCCESS_BASE, SUCCESS_BASE + SUCCESS_PRECISION_BONUS] = [5.0, 7.0].
SUCCESS_BASE = 5.0
SUCCESS_PRECISION_BONUS = 2.0

#: TPR_position/TPR_orientation weights -- equal, unlike V6's 0.425 orientation-only weighting.
POSITION_PROGRESS_WEIGHT = 1.0
ORIENTATION_PROGRESS_WEIGHT = 1.0
#: Regression (error got worse) damping factor -- same numeric value as V6's REGRESSION_DAMPING,
#: reused for the identical purpose (damping a negative progress term), now applied to a
#: normalized progress ratio instead of a raw MDE/MOE delta.
REGRESSION_DAMPING = 0.25
#: shape(progress) clips |progress| to this bound before damping/scaling.
PROGRESS_CLIP = 1.0

#: r_attempt: charged on every non-success rescue attempt; 0.0 on success. Same numeric value as
#: V6's DEFAULT_INCOMPLETE_TCR, now its own independent term rather than folded into TCR.
INCOMPLETE_ATTEMPT_PENALTY = -0.003

#: r_continuity = -CONTINUITY_WEIGHT * continuity_metric, continuity_metric clipped to
#: [0, CONTINUITY_CLIP]. Bounded to [-0.2, 0].
CONTINUITY_WEIGHT = 0.2
CONTINUITY_CLIP = 1.0

#: Terminal reward forced when attempt_index >= MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT and the
#: attempt did not reach the completion standard. Unchanged value from V6 (-3.0): V7 keeps the
#: same terminal penalty scale even though the rest of the reward was rescaled.
TIMEOUT_REWARD = -3.0

#: Documentation-only flags mirrored into configs/mpdik_reward_v7.json; the runtime reward module
#: never branches on these constants -- they exist so a reader of this file (or the config) sees
#: explicitly that V7 does not use RMSE, a late-attempt penalty, or V6's fixed initial MDE/MOE.
REWARD_USES_RMSE = False
REWARD_USES_LATE_PENALTY = False
REWARD_USES_FIXED_INITIAL_MDE_MOE = False

#: V6/V7 spec section 8/9: on an unresolved waypoint, the best finite rescue candidate (by the
#: V6/V7 spec section 7 ranking key) is propagated; with no finite rescue candidate at all, the
#: waypoint's own starting seed (``q_waypoint_start``) is kept unchanged. There is no "last
#: successful waypoint" fallback and no rollback to any earlier waypoint. UNCHANGED from V6: V7
#: adds no failure-propagation gate.
RECOVERY_POLICY_BEST_FINITE_RESCUE_PROPAGATION = "dls_first_ppo_rescue_best_finite_result_propagation"
KNOWN_RECOVERY_POLICIES = frozenset({RECOVERY_POLICY_BEST_FINITE_RESCUE_PROPAGATION})

#: Dataset V5 shape facts, asserted by the loader rather than assumed by callers. Dataset V5
#: itself is unmodified from V1-V6 and is never re-generated or resampled by this package -- its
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
