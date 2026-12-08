"""KR810-MPDIK-V6-DLS-FIRST-PPO-RESCUE-20D Gymnasium environment for Dataset V5 (kr810_mpdik_v6).

Every waypoint always runs a full DLS baseline solve first, seeded from ``q_waypoint_start`` (the
previous waypoint's *selected* solution, or ``q_initial`` at waypoint 0 of a trial):

    baseline = solve_dls_until_converged(q_seed=q_waypoint_start, target_pose=T[k], max_iterations=300)

A baseline success is kept as-is; PPO is never called and no PPO transition is created for that
waypoint. A baseline **failure** is discarded outright -- its own joint result never becomes
``current_q``, never enters the candidate pool, and never propagates to the next waypoint -- and
opens a PPO rescue: up to 1000 attempts, each exactly one absolute-joint PPO seed plus one full
DLS solve. Rescue's first observation is built from ``q_waypoint_start``; after each finite
rescue failure, ``q_current`` is updated to that attempt's own ``result.q_solution`` so the next
observation is built from it. Each individual DLS solve itself starts from the absolute seed PPO
just produced for that attempt -- never from ``q_waypoint_start`` and never from the discarded
baseline -- stopping the instant one succeeds. If the baseline and all 1000 rescue attempts fail, the best
finite rescue candidate seen (ranked by ``srpdik.mpdik_candidate_ranking``, computed only from
each attempt's own final ``q_solution``) becomes the waypoint's selected solution; with no finite
rescue candidate at all, the waypoint keeps ``q_waypoint_start`` unchanged. Either way the
trajectory always continues to all 200 waypoints, never rolling back to an earlier waypoint.

Gym semantics (V6 spec section 6): one episode is still one 200-waypoint trial, but PPO only ever
sees a *rescue attempt* as a step -- baseline-success waypoints are fast-forwarded internally
(inside ``reset()``/``step()``, never as a fake Gym transition) and never reach ``step()``.
``reset()`` may fast-forward across several whole trials if a trial completes 200/200 by baseline
alone; ``step()`` only ever fast-forwards to the end of the *current* trial.
"""

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from srpdik.dls.solver import DLSResult, solve_dls_until_converged
from srpdik.exceptions import EnvironmentError_
from srpdik.features.mpdik_observation import (
    MPDIKObservationConfig,
    build_mpdik_observation,
)
from srpdik.kinematics.forward_kinematics import forward_kinematics
from srpdik.kinematics.model_loader import ModelContext, load_model_context
from srpdik.kinematics.pose_error import full_pose_error, orientation_geodesic_angle
from srpdik.kinematics.quaternion_utils import quaternion_wxyz_to_matrix
from srpdik.mpdik_candidate_ranking import (
    RescueCandidate,
    build_rescue_candidate,
    candidate_is_better,
)
from srpdik.mpdik_config import MPDIKFullConfig, load_mpdik_full_config
from srpdik.mpdik_constants import (
    ACTION_DIM,
    MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT,
    METHOD_NAME,
    METHOD_VERSION,
    OBSERVATION_DIM,
    OBSERVATION_SCHEMA_VERSION,
    WAYPOINTS_PER_TRIAL,
)
from srpdik.policy.mpdik_action import MPDIKActionError, map_action_to_dls_seed
from srpdik.policy.mpdik_reward import (
    MPDIKRewardBreakdown,
    compute_mpdik_reward,
    initial_best_errors,
    normalized_orientation_error,
    normalized_position_error,
)

#: A generous, finite safety bound on how many waypoints ``reset()`` may fast-forward through
#: (across possibly several fully-successful trials) while searching for the next waypoint that
#: needs a PPO rescue -- five full passes over the whole 630-trial dataset. Never expected to be
#: hit against the real deterministic scheduler (some fraction of real Dataset V5 waypoints fail
#: the DLS baseline); it exists only so a pathological "every waypoint always succeeds" run (e.g.
#: a test double, or a scheduler stuck repeating a single always-succeeding trial) fails closed
#: instead of hanging forever.
_MAX_RESET_FASTFORWARD_WAYPOINTS = 200 * 630 * 5


def pose_errors_of(
    model_context: ModelContext, q: np.ndarray, target_position: np.ndarray, target_rotation: np.ndarray
) -> Tuple[float, float]:
    """``(DE, theta_deg)`` of ``q`` against a target pose (V7 spec section 4.1), via one FK call.
    Used both for a finite DLS result (whose errors are already known), to recompute the
    reward-relevant errors of ``current_q`` after a non-finite rescue attempt (V6/V7 spec
    section 9.8/4.6), which leaves ``current_q`` itself unchanged, and to seed the V7 reward's
    ``best_ep``/``best_eo`` anchor from ``q_waypoint_start`` (V7 spec section 4.2). V6's cosine-
    distance ``OE`` metric is not computed here -- V7's reward normalizes ``theta_deg`` directly
    against ``ORIENTATION_ERROR_THRESHOLD_DEG``, never a cosine-distance transform of it.
    """
    data = model_context.new_data()
    pose = forward_kinematics(model_context, q, data=data)
    e = full_pose_error(target_position, target_rotation, pose.position, pose.rotation_matrix)
    de = float(np.linalg.norm(e[:3]))
    theta_rad = orientation_geodesic_angle(target_rotation, pose.rotation_matrix)
    theta_deg = float(np.degrees(theta_rad))
    return de, theta_deg


@dataclass
class AttemptOutcome:
    """Result of executing exactly one PPO rescue attempt (one seed, one full DLS solve)."""

    kind: str  # "action_non_finite" | "result_non_finite" | "success" | "finite_failure"
    bounded_action: Optional[np.ndarray]
    q_seed: Optional[np.ndarray]
    dls_result: Optional[DLSResult]


def execute_rescue_attempt(
    model_context: ModelContext,
    dls_config: dict,
    action: np.ndarray,
    target_position: np.ndarray,
    target_rotation: np.ndarray,
) -> AttemptOutcome:
    """Absolute action mapping -> one full DLS solve (V6 spec section 6). Shared by the Gym
    training env and the deterministic evaluator so both run identical rescue-attempt mechanics
    (V6 spec section 12 training/evaluation parity).
    """
    try:
        mapping = map_action_to_dls_seed(model_context, action)
    except MPDIKActionError:
        return AttemptOutcome(kind="action_non_finite", bounded_action=None, q_seed=None, dls_result=None)

    dls_result = solve_dls_until_converged(
        model_context, mapping.q_seed, target_position, target_rotation, dls_config
    )
    result_finite = (
        dls_result.is_finite()
        and math.isfinite(dls_result.position_error_m)
        and math.isfinite(dls_result.orientation_error_deg)
    )
    if not result_finite:
        return AttemptOutcome(
            kind="result_non_finite", bounded_action=mapping.bounded_action, q_seed=mapping.q_seed,
            dls_result=dls_result,
        )
    if dls_result.success:
        return AttemptOutcome(
            kind="success", bounded_action=mapping.bounded_action, q_seed=mapping.q_seed,
            dls_result=dls_result,
        )
    return AttemptOutcome(
        kind="finite_failure", bounded_action=mapping.bounded_action, q_seed=mapping.q_seed,
        dls_result=dls_result,
    )


@dataclass
class _RescueState:
    """Everything a waypoint's active PPO rescue needs, live across ``step()`` calls."""

    waypoint_index: int
    target_position: np.ndarray
    target_rotation: np.ndarray
    target_quaternion: np.ndarray
    q_waypoint_start: np.ndarray  # never mutated; the waypoint's own starting seed
    q_current: np.ndarray  # V6 spec section 5.2; starts equal to q_waypoint_start
    best_candidate: Optional[RescueCandidate] = None
    attempt_index: int = 1  # 1-indexed: the attempt this state's observation is FOR
    #: V7 spec section 4.2: the TPR anchor, seeded in ``_init_rescue`` from the actual pre-rescue
    #: state (q_waypoint_start and the failed baseline), never from a fixed constant.
    best_ep: float = 1.0
    best_eo: float = 1.0
    non_finite_attempts: int = 0
    baseline_dls_iterations: int = 0
    baseline_position_error_m: float = 0.0
    baseline_orientation_error_deg: float = 0.0
    baseline_solve_time_ms: float = 0.0
    baseline_failure_reason: Optional[str] = None
    #: V6 prompt section 4.7: distinct from ``baseline_solve_time_ms`` -- these track only the
    #: rescue's own DLS solves (one per attempt that actually reached ``solve_dls_until_converged``,
    #: i.e. every attempt except an ``action_non_finite`` one), never the discarded baseline.
    rescue_last_dls_solve_time_ms: float = 0.0
    rescue_total_dls_solve_time_ms: float = 0.0


@dataclass
class _TrialEpisodeState:
    trial_index: int
    target_positions: np.ndarray  # (200, 3)
    target_rotations: np.ndarray  # (200, 3, 3)
    target_quaternions_wxyz: np.ndarray  # (200, 4)
    q_trial_initial: np.ndarray
    q_reference: np.ndarray  # q_seed,k -> the waypoint start seed for waypoint_index
    waypoint_index: int = 0
    waypoints_succeeded: int = 0
    waypoints_failed: int = 0


def _observation_config_from(config: MPDIKFullConfig) -> MPDIKObservationConfig:
    return MPDIKObservationConfig(
        position_error_scale_m=config.observation.position_error_scale_m,
        target_position_scale_m=config.observation.target_position_scale_m,
        orientation_error_scale_rad=config.observation.orientation_error_scale_rad,
        schema_version=config.observation.schema_version,
        config_hash=config.observation.config_hash,
    )


class MPDIKTrajectoryEnv(gym.Env):
    """One episode = one Dataset V5 trial-run: 200 waypoints, DLS-first with PPO rescue-on-failure.

    PPO is consulted only inside a rescue (after the mandatory baseline failed on a waypoint);
    baseline-success waypoints are resolved and recorded without ever reaching ``step()``.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        dataset,
        config: Optional[MPDIKFullConfig] = None,
        model_context: Optional[ModelContext] = None,
        *,
        scheduler=None,
        env_rank: int = 0,
    ) -> None:
        super().__init__()
        self.model_context = model_context if model_context is not None else load_model_context()
        self.config = config if config is not None else load_mpdik_full_config()
        self.dataset = dataset
        self.scheduler = scheduler
        self.env_rank = int(env_rank)

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBSERVATION_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(ACTION_DIM,), dtype=np.float32)
        self._obs_config = _observation_config_from(self.config)

        from srpdik.dls.locked_config import load_locked_dls_config

        self._dls_config = load_locked_dls_config()
        self.max_ppo_attempts = int(self.config.environment.max_ppo_attempts_per_failed_waypoint)
        self.recovery_policy = self.config.environment.recovery_policy
        self._trial_state: Optional[_TrialEpisodeState] = None
        self._rescue: Optional[_RescueState] = None
        #: Completed-waypoint records for the episode(s) run on this env instance.
        self.waypoint_records: list = []

    # -- helpers -------------------------------------------------------------------------

    @property
    def _joint_lower(self) -> np.ndarray:
        return self.model_context.operational_lower_rad

    @property
    def _joint_upper(self) -> np.ndarray:
        return self.model_context.operational_upper_rad

    def _next_trial_index(self) -> int:
        if self.scheduler is not None:
            return int(self.scheduler.next_trial(self.env_rank))
        return 0

    def _start_new_trial(self, trial_index: int) -> None:
        num_trials = int(self.config.environment.num_trials)
        if not (0 <= trial_index < num_trials):
            raise EnvironmentError_(f"trial_index {trial_index} out of range [0, {num_trials})")
        # The real Dataset V5 always provides exactly waypoints_per_trial (200) rows; this reads
        # the trial's own array length rather than the config constant so a test double with a
        # shorter per-trial array is handled the same way, without a special case.
        waypoints = int(self.dataset.target_position[trial_index].shape[0])

        positions = np.asarray(self.dataset.target_position[trial_index], dtype=np.float64)
        quaternions = np.asarray(
            self.dataset.target_quaternion_wxyz[trial_index], dtype=np.float64
        )  # used exactly as stored -- never renormalized or sign-flipped
        rotations = np.stack(
            [quaternion_wxyz_to_matrix(quaternions[k]) for k in range(waypoints)], axis=0
        )
        q_initial = np.asarray(self.dataset.q_initial[trial_index], dtype=np.float64).copy()

        self._trial_state = _TrialEpisodeState(
            trial_index=trial_index,
            target_positions=positions,
            target_rotations=rotations,
            target_quaternions_wxyz=quaternions,
            q_trial_initial=q_initial.copy(),
            q_reference=q_initial.copy(),
        )
        self._rescue = None

    def _init_rescue(self, waypoint_index: int, baseline: DLSResult) -> None:
        """Open a rescue for a waypoint whose baseline failed. The failed baseline's own joint
        result is discarded outright (V6 spec section 4.3): rescue restarts from
        ``q_waypoint_start``, never from ``baseline.q_solution`` / ``q_best_iterate``.

        V7 spec section 4.2: the reward's TPR anchor (``best_ep``/``best_eo``) is seeded here from
        the *actual* pre-rescue state -- ``q_waypoint_start``'s own normalized errors and the
        failed baseline's own normalized errors -- never from a fixed constant. This is only a
        reward anchor: the baseline's ``q_solution`` itself is still discarded outright and never
        becomes ``q_current`` or a candidate.
        """
        state = self._trial_state
        q_waypoint_start = state.q_reference.copy()
        target_position = state.target_positions[waypoint_index]
        target_rotation = state.target_rotations[waypoint_index]

        de_start, theta_deg_start = pose_errors_of(
            self.model_context, q_waypoint_start, target_position, target_rotation
        )
        ep_start = normalized_position_error(de_start)
        eo_start = normalized_orientation_error(theta_deg_start)
        ep_baseline = normalized_position_error(baseline.position_error_m)
        eo_baseline = normalized_orientation_error(baseline.orientation_error_deg)
        best_ep, best_eo = initial_best_errors(
            ep_start=ep_start, eo_start=eo_start, ep_baseline=ep_baseline, eo_baseline=eo_baseline
        )

        self._rescue = _RescueState(
            waypoint_index=waypoint_index,
            target_position=target_position,
            target_rotation=target_rotation,
            target_quaternion=state.target_quaternions_wxyz[waypoint_index],
            q_waypoint_start=q_waypoint_start,
            q_current=q_waypoint_start.copy(),
            best_candidate=None,
            attempt_index=1,
            best_ep=best_ep,
            best_eo=best_eo,
            non_finite_attempts=0,
            baseline_dls_iterations=int(baseline.iterations),
            baseline_position_error_m=float(baseline.position_error_m),
            baseline_orientation_error_deg=float(baseline.orientation_error_deg),
            baseline_solve_time_ms=float(baseline.solve_time_ms),
            baseline_failure_reason=baseline.failure_reason,
        )

    def _build_rescue_observation(self) -> np.ndarray:
        rescue = self._rescue
        return build_mpdik_observation(
            self.model_context,
            rescue.q_current,
            rescue.target_position,
            rescue.target_quaternion,
            config=self._obs_config,
        )

    def _record_baseline_success(self, waypoint_index: int, baseline: DLSResult) -> None:
        state = self._trial_state
        state.waypoints_succeeded += 1
        self.waypoint_records.append(
            {
                "trial_index": int(state.trial_index),
                "waypoint_index": int(waypoint_index),
                "baseline_success": True,
                "baseline_dls_iterations": int(baseline.iterations),
                "baseline_position_error_mm": float(baseline.position_error_m) * 1000.0,
                "baseline_orientation_error_deg": float(baseline.orientation_error_deg),
                "ppo_rescue_used": False,
                "ppo_attempts_used": 0,
                "ppo_rescue_success": False,
                "successful_attempt_index": None,
                "waypoint_success": True,
                "waypoint_source": "baseline_success",
                "q_solution": baseline.q_solution.tolist(),
                "position_error_m": float(baseline.position_error_m),
                "position_error_mm": float(baseline.position_error_m) * 1000.0,
                "orientation_error_deg": float(baseline.orientation_error_deg),
                "best_candidate_primary_score": None,
                "best_candidate_attempt_index": None,
                "non_finite_attempts": 0,
                "success": True,
                "non_finite_result": False,
                # V6 prompt section 4.7: distinct, unambiguous solve-time fields. A baseline
                # success never opens a rescue, so the rescue-specific fields are all zero/None and
                # the waypoint's total solver time is exactly the baseline's own solve time.
                "baseline_dls_solve_time_ms": float(baseline.solve_time_ms),
                "rescue_last_dls_solve_time_ms": None,
                "rescue_total_dls_solve_time_ms": 0.0,
                "waypoint_total_solver_time_ms": float(baseline.solve_time_ms),
                "dls_solve_time_ms": float(baseline.solve_time_ms),  # back-compat alias
                "dls_failure_reason": "",
                "total_reward": None,
            }
        )

    def _record_rescue_resolution(
        self, *, success: bool, attempts_used: int, successful_attempt_index: Optional[int],
        q_solution: np.ndarray, position_error_m: float, orientation_error_deg: float,
        reward: float, source: str,
    ) -> None:
        rescue = self._rescue
        state = self._trial_state
        best = rescue.best_candidate
        self.waypoint_records.append(
            {
                "trial_index": int(state.trial_index),
                "waypoint_index": int(rescue.waypoint_index),
                "baseline_success": False,
                "baseline_dls_iterations": rescue.baseline_dls_iterations,
                "baseline_position_error_mm": rescue.baseline_position_error_m * 1000.0,
                "baseline_orientation_error_deg": rescue.baseline_orientation_error_deg,
                "ppo_rescue_used": True,
                "ppo_attempts_used": int(attempts_used),
                "ppo_rescue_success": bool(success),
                "successful_attempt_index": successful_attempt_index,
                "waypoint_success": bool(success),
                "waypoint_source": source,
                "q_solution": np.asarray(q_solution, dtype=np.float64).tolist(),
                "position_error_m": float(position_error_m),
                "position_error_mm": float(position_error_m) * 1000.0
                if math.isfinite(position_error_m) else position_error_m,
                "orientation_error_deg": float(orientation_error_deg),
                "best_candidate_primary_score": float(best.primary_score) if best is not None else None,
                "best_candidate_attempt_index": int(best.attempt_index) if best is not None else None,
                "non_finite_attempts": int(rescue.non_finite_attempts),
                "success": bool(success),
                "non_finite_result": False,
                # V6 prompt section 4.7: distinct, unambiguous solve-time fields -- the baseline's
                # own solve time (discarded joint result, but its solve still cost this much time),
                # the rescue's own last and total DLS-solve time (never the baseline's), and the
                # waypoint's total solver wall time (baseline + every rescue attempt's DLS solve).
                "baseline_dls_solve_time_ms": rescue.baseline_solve_time_ms,
                "rescue_last_dls_solve_time_ms": rescue.rescue_last_dls_solve_time_ms,
                "rescue_total_dls_solve_time_ms": rescue.rescue_total_dls_solve_time_ms,
                "waypoint_total_solver_time_ms": (
                    rescue.baseline_solve_time_ms + rescue.rescue_total_dls_solve_time_ms
                ),
                # Back-compat alias: previously this field silently meant "the baseline's solve
                # time" even for a rescue-resolved waypoint. It now means the waypoint's total
                # solver time, matching what a single ambiguous field should mean.
                "dls_solve_time_ms": (
                    rescue.baseline_solve_time_ms + rescue.rescue_total_dls_solve_time_ms
                ),
                "dls_failure_reason": "" if success else (rescue.baseline_failure_reason or ""),
                "total_reward": float(reward),
            }
        )

    def _finalize_rescue_success(self, dls_result: DLSResult, attempt_index: int, reward: float) -> None:
        state = self._trial_state
        state.waypoints_succeeded += 1
        state.q_reference = dls_result.q_solution.copy()
        self._record_rescue_resolution(
            success=True, attempts_used=attempt_index, successful_attempt_index=attempt_index,
            q_solution=dls_result.q_solution, position_error_m=dls_result.position_error_m,
            orientation_error_deg=dls_result.orientation_error_deg, reward=reward,
            source="ppo_rescue_success",
        )
        self._rescue = None

    def _finalize_rescue_unresolved(self, attempts_used: int, reward: float) -> None:
        state = self._trial_state
        rescue = self._rescue
        state.waypoints_failed += 1
        if rescue.best_candidate is not None:
            q_selected = rescue.best_candidate.q
            position_error_m = rescue.best_candidate.position_error_m
            orientation_error_deg = rescue.best_candidate.orientation_error_deg
            source = "ppo_rescue_best_finite_failure"
        else:
            q_selected = rescue.q_waypoint_start
            de, theta_deg = pose_errors_of(
                self.model_context, q_selected, rescue.target_position, rescue.target_rotation
            )
            position_error_m = de
            orientation_error_deg = theta_deg
            source = "no_finite_rescue_keep_waypoint_start"
        state.q_reference = np.asarray(q_selected, dtype=np.float64).copy()
        self._record_rescue_resolution(
            success=False, attempts_used=attempts_used, successful_attempt_index=None,
            q_solution=q_selected, position_error_m=position_error_m,
            orientation_error_deg=orientation_error_deg, reward=reward, source=source,
        )
        self._rescue = None

    def _advance_within_trial(self):
        """Run the mandatory DLS baseline over the current trial's remaining waypoints.

        Returns ``("rescue", observation, info)`` at the first baseline failure, or
        ``("trial_complete", None, None)`` once waypoint 199 has been processed with no
        outstanding failure.
        """
        state = self._trial_state
        trial_length = len(state.target_positions)
        while state.waypoint_index < trial_length:
            k = state.waypoint_index
            target_position = state.target_positions[k]
            target_rotation = state.target_rotations[k]

            if not (
                np.all(np.isfinite(state.q_reference))
                and np.all(np.isfinite(target_position))
                and np.all(np.isfinite(target_rotation))
            ):
                raise EnvironmentError_(
                    "non-finite target pose or q_reference encountered with no finite fallback "
                    f"state (trial {state.trial_index}, waypoint {k})"
                )

            baseline = solve_dls_until_converged(
                self.model_context, state.q_reference, target_position, target_rotation, self._dls_config
            )
            if baseline.success:
                self._record_baseline_success(k, baseline)
                state.q_reference = baseline.q_solution.copy()
                state.waypoint_index += 1
                continue

            self._init_rescue(k, baseline)
            observation = self._build_rescue_observation()
            info = self._rescue_info(attempt=1, baseline=baseline)
            return "rescue", observation, info

        return "trial_complete", None, None

    def _rescue_info(self, *, attempt: int, baseline: Optional[DLSResult] = None) -> dict:
        rescue = self._rescue
        state = self._trial_state
        info = {
            "method": METHOD_NAME,
            "algorithm_version": METHOD_VERSION,
            "trial_index": int(state.trial_index),
            "waypoint_index": int(rescue.waypoint_index),
            "rescue_attempt_index": int(attempt),
            "max_ppo_attempts": self.max_ppo_attempts,
            "observation_schema_version": OBSERVATION_SCHEMA_VERSION,
        }
        if baseline is not None:
            info["baseline_dls_iterations"] = int(baseline.iterations)
            info["baseline_position_error_mm"] = float(baseline.position_error_m) * 1000.0
            info["baseline_orientation_error_deg"] = float(baseline.orientation_error_deg)
        return info

    def _terminal_observation(self) -> np.ndarray:
        """A valid-shape, finite observation for the terminal Gym transition. Its content is not
        used to seed any further solve; SB3 discards it once ``terminated=True`` is handled.
        """
        state = self._trial_state
        last_k = len(state.target_positions) - 1
        return build_mpdik_observation(
            self.model_context,
            state.q_reference,
            state.target_positions[last_k],
            state.target_quaternions_wxyz[last_k],
            config=self._obs_config,
        )

    # -- gym API -------------------------------------------------------------------------

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        options = options or {}

        explicit_trial = options.get("trial_index")
        self._start_new_trial(int(explicit_trial) if explicit_trial is not None else self._next_trial_index())

        fastforward_budget = _MAX_RESET_FASTFORWARD_WAYPOINTS
        while True:
            kind, observation, info = self._advance_within_trial()
            if kind == "rescue":
                info = dict(info)
                info["horizon"] = WAYPOINTS_PER_TRIAL
                info["recovery_policy"] = self.recovery_policy
                info["quaternion_convention"] = self.config.environment.quaternion_convention
                return observation, info

            fastforward_budget -= WAYPOINTS_PER_TRIAL
            if fastforward_budget <= 0:
                raise EnvironmentError_(
                    "reset() exceeded its safety bound while searching across trials for a "
                    "waypoint that needs a PPO rescue (every waypoint seen so far succeeded by "
                    "DLS baseline alone)"
                )
            self._start_new_trial(self._next_trial_index())

    def step(self, action):
        if self._rescue is None:
            raise EnvironmentError_(
                "step() called without an active PPO rescue -- baseline-success waypoints never "
                "reach step(); call reset() first or check the caller's control flow"
            )
        rescue = self._rescue
        attempt_index = rescue.attempt_index
        is_final_attempt = attempt_index >= self.max_ppo_attempts

        outcome = execute_rescue_attempt(
            self.model_context, self._dls_config, action, rescue.target_position, rescue.target_rotation,
        )
        if outcome.dls_result is not None:
            # V6 prompt section 4.7: only attempts that actually reached a full DLS solve (i.e.
            # not "action_non_finite", where the seed mapping itself failed before any solve) add
            # to the rescue's own solve-time total -- never the discarded baseline's.
            attempt_solve_time_ms = float(outcome.dls_result.solve_time_ms)
            rescue.rescue_last_dls_solve_time_ms = attempt_solve_time_ms
            rescue.rescue_total_dls_solve_time_ms += attempt_solve_time_ms

        if outcome.kind in ("action_non_finite", "result_non_finite"):
            # V6/V7 spec section 9.8/4.6: current_q, best_ep/best_eo and the candidate pool are
            # all left untouched; the reward is computed from current_q's own (already-known-
            # incomplete) errors against the target, with q_eval = q_current (V7 spec section 4.6).
            rescue.non_finite_attempts += 1
            de, theta_deg = pose_errors_of(
                self.model_context, rescue.q_current, rescue.target_position, rescue.target_rotation
            )
            breakdown = compute_mpdik_reward(
                distance_error_m=de, orientation_error_deg=theta_deg,
                best_ep=rescue.best_ep, best_eo=rescue.best_eo,
                q_eval=rescue.q_current, q_waypoint_start=rescue.q_waypoint_start,
                joint_lower=self._joint_lower, joint_upper=self._joint_upper,
                timed_out=is_final_attempt,
            )
            reward = breakdown.total
            if is_final_attempt:
                self._finalize_rescue_unresolved(attempt_index, reward)
                return self._finish_step(reward, breakdown, waypoint_resolved=True)
            rescue.attempt_index = attempt_index + 1
            observation = self._build_rescue_observation()
            info = self._rescue_info(attempt=rescue.attempt_index)
            info.update(breakdown.as_info())
            return observation, reward, False, False, info

        # success or finite_failure: both have a finite dls_result with known DE/theta.
        dls_result = outcome.dls_result
        de = float(dls_result.position_error_m)
        theta_deg = float(dls_result.orientation_error_deg)
        breakdown = compute_mpdik_reward(
            distance_error_m=de, orientation_error_deg=theta_deg,
            best_ep=rescue.best_ep, best_eo=rescue.best_eo,
            q_eval=dls_result.q_solution, q_waypoint_start=rescue.q_waypoint_start,
            joint_lower=self._joint_lower, joint_upper=self._joint_upper,
            timed_out=is_final_attempt,
        )
        reward = breakdown.total
        rescue.best_ep, rescue.best_eo = breakdown.best_position_error_next, breakdown.best_orientation_error_next

        if outcome.kind == "success":
            self._finalize_rescue_success(dls_result, attempt_index, reward)
            return self._finish_step(reward, breakdown, waypoint_resolved=True)

        # finite_failure: this attempt's own q_solution becomes current_q (V6 spec section 5.2),
        # regardless of whether it beats the incumbent best candidate.
        rescue.q_current = np.asarray(dls_result.q_solution, dtype=np.float64).copy()
        candidate = build_rescue_candidate(
            dls_result.q_solution, de, theta_deg, attempt_index=attempt_index
        )
        if rescue.best_candidate is None or candidate_is_better(candidate, rescue.best_candidate):
            rescue.best_candidate = candidate

        if is_final_attempt:
            self._finalize_rescue_unresolved(attempt_index, reward)
            return self._finish_step(reward, breakdown, waypoint_resolved=True)

        rescue.attempt_index = attempt_index + 1
        observation = self._build_rescue_observation()
        info = self._rescue_info(attempt=rescue.attempt_index)
        info.update(breakdown.as_info())
        return observation, reward, False, False, info

    def _finish_step(self, reward: float, breakdown: MPDIKRewardBreakdown, *, waypoint_resolved: bool):
        """Common tail of a resolved rescue (success or unresolved): advance the waypoint index,
        fast-forward the baseline through the rest of the current trial, and either hand PPO the
        next rescue observation or terminate the episode.
        """
        assert waypoint_resolved
        state = self._trial_state
        state.waypoint_index += 1
        kind, observation, info = self._advance_within_trial()
        if kind == "rescue":
            info = dict(info)
            info.update(breakdown.as_info())
            return observation, reward, False, False, info

        observation = self._terminal_observation()
        info = {
            "method": METHOD_NAME,
            "algorithm_version": METHOD_VERSION,
            "trial_index": int(state.trial_index),
            "trial_completed": True,
            "trial_waypoints_succeeded": int(state.waypoints_succeeded),
            "trial_waypoints_failed": int(state.waypoints_failed),
            "trial_success": bool(state.waypoints_succeeded >= len(state.target_positions)),
        }
        info.update(breakdown.as_info())
        return observation, reward, True, False, info

    def drain_waypoint_records(self) -> list:
        """Return and clear the completed-waypoint records accumulated on this env."""
        records, self.waypoint_records = self.waypoint_records, []
        return records

    def close(self):
        self._trial_state = None
        self._rescue = None
