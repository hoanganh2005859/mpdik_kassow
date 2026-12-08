"""MPDIK-PPO-DLS Gymnasium environments (prompt sections 2, 8, 9).

One ``step()`` is exactly **one PPO-DLS cycle on the current target** (Point-IK sample or
trajectory waypoint) -- not a full waypoint solve. The locked order per cycle (prompt section 8):

    1-2. map the 7-D PPO action to an absolute joint target (``map_action_to_joint_target``)
    3.   move the robot to that target
    4.   score DE/OE/theta at that PPO-only state
    5-6. if not already at the target, run exactly one ``dls_single_update`` (never a full solve)
    7.   move the robot to the DLS result (or stay at the PPO state if DLS was skipped/failed)
    8.   score final DE/OE/theta
    9.   compute the paper reward (``srpdik.policy.mpdik_reward``) for the whole cycle
    10.  update previous_action, MDE/MOE minima, target-step counter
    11.  if the target is complete, end the Point-IK task or advance to the next waypoint
    12.  otherwise, if not timed out, the next PPO step continues from the current state

``solve_dls_until_converged`` is never called inside a step -- only during trajectory burn-in
(locked-DLS prefix, same strategy the legacy SR-PPO env uses for a mid-trajectory reset) and by
the pure-DLS evaluation mode, neither of which is a training step boundary.

Two environments share the cycle core:

- :class:`MPDIKPointIKEnv` -- primary training mode (prompt section 9.1): one target per episode.
- :class:`MPDIKTrajectoryEnv` -- trajectory tracking (prompt section 9.2): 400 waypoints/episode
  (or a window), each processed as a multi-cycle MPDIK target with warm-start recovery on
  timeout/failure.

Neither environment reads a dataset ``q_reference``/``q_target_reference`` field, and neither
computes a paired pure-DLS baseline as part of the reward -- that comparison is evaluation-only
(prompt section 11).
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple, Union

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from srpdik.data.dataset_v2 import DatasetV2, TrajectoryTargets, TrialRecord
from srpdik.data.point_ik_dataset import PointIKDatasetV2, PointIKSample
from srpdik.dls.solver import dls_single_update, solve_dls_until_converged
from srpdik.exceptions import EnvironmentError_
from srpdik.features.mpdik_observation import (
    MPDIKObservationConfig,
    build_mpdik_observation,
)
from srpdik.kinematics.forward_kinematics import forward_kinematics
from srpdik.kinematics.model_loader import ModelContext, load_model_context
from srpdik.mpdik_config import MPDIKFullConfig, load_mpdik_full_config
from srpdik.mpdik_constants import (
    ACTION_DIM,
    METHOD_NAME,
    NUM_JOINTS,
    OBSERVATION_DIM,
    OBSERVATION_SCHEMA_VERSION,
    RECOVERY_POLICY_LAST_SUCCESSFUL_THEN_TRIAL_INITIAL,
)
from srpdik.policy.mpdik_action import MPDIKActionError, map_action_to_joint_target
from srpdik.policy.mpdik_reward import (
    compute_mpdik_reward,
    distance_error,
    is_target_complete,
    new_target_minima,
    orientation_error_from_rotations,
)
from srpdik.utils.seeding import derive_seed

_ZERO_ACTION = np.zeros(ACTION_DIM, dtype=np.float64)


@dataclass(frozen=True)
class MPDIKCycleResult:
    """Everything one PPO-DLS cycle produced, for state update and ``info``."""

    q_before: np.ndarray
    q_after_ppo: np.ndarray
    q_after_dls: np.ndarray
    bounded_action: np.ndarray
    ppo_only_success: bool
    dls_executed: bool
    dls_step_failure_reason: Optional[str]
    de_after_ppo: float
    oe_after_ppo: float
    theta_deg_after_ppo: float
    de_final: float
    oe_final: float
    theta_deg_final: float
    reward: "object"  # srpdik.policy.mpdik_reward.MPDIKRewardBreakdown
    target_step_next: int


def run_mpdik_cycle(
    model_context: ModelContext,
    dls_config: dict,
    *,
    q_before: np.ndarray,
    action: np.ndarray,
    target_position: np.ndarray,
    target_rotation: np.ndarray,
    mde_prev: float,
    moe_prev: float,
    target_step: int,
    max_mpdik_steps_per_target: int,
    incomplete_tcr: float,
) -> MPDIKCycleResult:
    """Run exactly one PPO-DLS cycle (prompt section 8, steps 1-9).

    Raises:
        MPDIKActionError: propagated from ``map_action_to_joint_target`` on a non-finite/wrong
            shape action -- the caller must treat this as a fatal, truncated step.
    """
    mapping = map_action_to_joint_target(model_context, action)
    q_after_ppo = mapping.q_target

    data = model_context.new_data()
    fk_ppo = forward_kinematics(model_context, q_after_ppo, data=data)
    de_ppo = distance_error(target_position, fk_ppo.position)
    oe_ppo, _theta_ppo_rad, theta_ppo_deg = orientation_error_from_rotations(
        target_rotation, fk_ppo.rotation_matrix
    )
    ppo_only_success = is_target_complete(de_ppo, theta_ppo_deg)

    dls_executed = False
    dls_failure_reason = None
    q_after_dls = q_after_ppo
    if not ppo_only_success:
        dls_step = dls_single_update(
            model_context, q_after_ppo, target_position, target_rotation, dls_config, data=data
        )
        dls_executed = True
        dls_failure_reason = dls_step.failure_reason
        q_after_dls = dls_step.q_next

    fk_final = forward_kinematics(model_context, q_after_dls, data=data)
    de_final = distance_error(target_position, fk_final.position)
    oe_final, _theta_final_rad, theta_final_deg = orientation_error_from_rotations(
        target_rotation, fk_final.rotation_matrix
    )

    target_step_next = int(target_step) + 1
    timed_out = target_step_next >= int(max_mpdik_steps_per_target)

    reward_breakdown = compute_mpdik_reward(
        distance_error_m=de_final,
        orientation_error=oe_final,
        theta_deg=theta_final_deg,
        mde_prev=mde_prev,
        moe_prev=moe_prev,
        timed_out=timed_out,
        incomplete_value=incomplete_tcr,
    )

    return MPDIKCycleResult(
        q_before=np.asarray(q_before, dtype=np.float64).copy(),
        q_after_ppo=q_after_ppo,
        q_after_dls=q_after_dls,
        bounded_action=mapping.bounded_action,
        ppo_only_success=bool(ppo_only_success),
        dls_executed=dls_executed,
        dls_step_failure_reason=dls_failure_reason,
        de_after_ppo=de_ppo,
        oe_after_ppo=oe_ppo,
        theta_deg_after_ppo=theta_ppo_deg,
        de_final=de_final,
        oe_final=oe_final,
        theta_deg_final=theta_final_deg,
        reward=reward_breakdown,
        target_step_next=target_step_next,
    )


def _cycle_info(result: MPDIKCycleResult, *, target_step: int, is_initial_state: bool,
                 current_waypoint: Optional[int], waypoint_completed: bool, waypoint_failed: bool) -> dict:
    reward = result.reward
    return {
        "method": METHOD_NAME,
        "q_before": result.q_before.tolist(),
        "q_after_ppo": result.q_after_ppo.tolist(),
        "q_after_dls": result.q_after_dls.tolist(),
        "ppo_action": result.bounded_action.tolist(),
        "ppo_only_success": result.ppo_only_success,
        "dls_executed": result.dls_executed,
        "dls_step_failure_reason": result.dls_step_failure_reason,
        "DE_after_ppo": result.de_after_ppo,
        "OE_after_ppo": result.oe_after_ppo,
        "theta_deg_after_ppo": result.theta_deg_after_ppo,
        "DE_final": result.de_final,
        "OE_final": result.oe_final,
        "theta_deg_final": result.theta_deg_final,
        "EF": reward.ef,
        "ET": reward.et,
        "TCR": reward.tcr,
        "DPR": reward.dpr,
        "OPR": reward.opr,
        "TPR": reward.tpr,
        "total_reward": reward.total,
        "target_step": target_step,
        "is_initial_state": bool(is_initial_state),
        "current_waypoint": current_waypoint,
        "waypoint_completed": bool(waypoint_completed),
        "waypoint_failed": bool(waypoint_failed),
    }


def _observation_config_from(config: MPDIKFullConfig) -> MPDIKObservationConfig:
    return MPDIKObservationConfig(
        distance_error_scale_m=config.observation.distance_error_scale_m,
        orientation_error_scale=config.observation.orientation_error_scale,
        max_target_step=config.observation.max_target_step,
        schema_version=config.observation.schema_version,
        config_hash=config.observation.config_hash,
    )


class _MPDIKEnvBase(gym.Env):
    """Shared Gymnasium wiring: spaces, config, model context."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        model_context: Optional[ModelContext] = None,
        config: Optional[MPDIKFullConfig] = None,
    ) -> None:
        super().__init__()
        self.model_context = model_context if model_context is not None else load_model_context()
        self.config = config if config is not None else load_mpdik_full_config()
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBSERVATION_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(ACTION_DIM,), dtype=np.float32)
        self._obs_config = _observation_config_from(self.config)
        self._closed = False

    def _build_observation(
        self, q: np.ndarray, previous_action: np.ndarray, target_position, target_rotation,
        *, target_step: int, is_initial_state: bool,
    ) -> Tuple[np.ndarray, float, float]:
        data = self.model_context.new_data()
        fk = forward_kinematics(self.model_context, q, data=data)
        de = distance_error(target_position, fk.position)
        oe, _theta_rad, _theta_deg = orientation_error_from_rotations(target_rotation, fk.rotation_matrix)
        observation = build_mpdik_observation(
            self.model_context,
            q,
            previous_action,
            distance_error_m=de,
            orientation_error=oe,
            target_step=target_step,
            is_initial_state=is_initial_state,
            config=self._obs_config,
        )
        return observation, de, oe

    def close(self):
        self._closed = True


@dataclass
class _PointIKEpisodeState:
    sample: PointIKSample
    target_position: np.ndarray
    target_rotation: np.ndarray
    q_current: np.ndarray
    previous_action: np.ndarray
    mde: float
    moe: float
    target_step: int
    first_decision_done: bool = False


class MPDIKPointIKEnv(_MPDIKEnvBase):
    """Point-IK: one target per episode, reset at the sample's ``q_initial`` (prompt 9.1)."""

    def __init__(
        self,
        dataset_root: Union[str, Path],
        config: Optional[MPDIKFullConfig] = None,
        model_context: Optional[ModelContext] = None,
        *,
        validation_authorized: bool = False,
    ) -> None:
        super().__init__(model_context=model_context, config=config)
        self.dataset = PointIKDatasetV2(
            Path(dataset_root),
            split=self.config.environment.split,
            training_mode=self.config.environment.training_mode,
            validation_authorized=validation_authorized,
        )
        self._sample_ids = self.dataset.sample_ids()
        if not self._sample_ids:
            raise EnvironmentError_(f"split {self.dataset.split!r} contains no Point-IK samples")

        from srpdik.dls.locked_config import load_locked_dls_config

        self._dls_config = load_locked_dls_config()
        self._state: Optional[_PointIKEpisodeState] = None

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        options = options or {}
        rng = (
            np.random.default_rng(derive_seed("srpdik.mpdik.point_ik.reset", seed))
            if seed is not None
            else self.np_random
        )

        sample_id = options.get("sample_id")
        if sample_id is None:
            sample_id = self._sample_ids[int(rng.integers(len(self._sample_ids)))]
        sample = self.dataset.sample(sample_id)

        from srpdik.kinematics.quaternion_utils import quaternion_wxyz_to_matrix

        target_rotation = quaternion_wxyz_to_matrix(sample.target_quaternion_wxyz)
        mde, moe = new_target_minima()
        self._state = _PointIKEpisodeState(
            sample=sample,
            target_position=sample.target_position.copy(),
            target_rotation=target_rotation,
            q_current=sample.q_initial.copy(),
            previous_action=_ZERO_ACTION.copy(),
            mde=mde,
            moe=moe,
            target_step=0,
        )

        observation, de, oe = self._build_observation(
            self._state.q_current,
            self._state.previous_action,
            self._state.target_position,
            self._state.target_rotation,
            target_step=0,
            is_initial_state=True,
        )
        info = {
            "sample_id": sample.sample_id,
            "difficulty_id": sample.difficulty_id,
            "split": self.dataset.split,
            "method": METHOD_NAME,
            "observation_schema_version": OBSERVATION_SCHEMA_VERSION,
            "dataset_fingerprint": self.dataset.manifest_fingerprint(),
            "DE": de,
            "OE": oe,
        }
        return observation, info

    def step(self, action):
        if self._state is None:
            raise EnvironmentError_("step() called before reset()")
        state = self._state
        is_initial_state = not state.first_decision_done

        try:
            result = run_mpdik_cycle(
                self.model_context,
                self._dls_config,
                q_before=state.q_current,
                action=action,
                target_position=state.target_position,
                target_rotation=state.target_rotation,
                mde_prev=state.mde,
                moe_prev=state.moe,
                target_step=state.target_step,
                max_mpdik_steps_per_target=self.config.reward.max_mpdik_steps_per_target,
                incomplete_tcr=self.config.reward.incomplete_tcr,
            )
        except MPDIKActionError as exc:
            info = {
                "method": METHOD_NAME,
                "fatal": True,
                "fatal_reason": str(exc),
                "is_initial_state": is_initial_state,
                "target_step": state.target_step,
                "current_waypoint": None,
                "waypoint_completed": False,
                "waypoint_failed": False,
            }
            observation, _de, _oe = self._build_observation(
                state.q_current, state.previous_action, state.target_position,
                state.target_rotation, target_step=state.target_step, is_initial_state=is_initial_state,
            )
            return observation, 0.0, False, True, info

        state.q_current = result.q_after_dls
        state.previous_action = result.bounded_action
        state.mde = result.reward.mde_next
        state.moe = result.reward.moe_next
        state.target_step = result.target_step_next
        state.first_decision_done = True

        done = result.reward.done
        timed_out = result.reward.timed_out
        terminated = bool(done or timed_out)

        observation, _de, _oe = self._build_observation(
            state.q_current, state.previous_action, state.target_position, state.target_rotation,
            target_step=state.target_step, is_initial_state=False,
        )
        info = _cycle_info(
            result,
            target_step=state.target_step,
            is_initial_state=is_initial_state,
            current_waypoint=None,
            waypoint_completed=done,
            waypoint_failed=timed_out,
        )
        info["sample_id"] = state.sample.sample_id
        return observation, float(result.reward.total), terminated, False, info


@dataclass
class _TrajectoryEpisodeState:
    trial: TrialRecord
    targets: TrajectoryTargets
    start_waypoint: int
    horizon: int
    is_true_trial_start: bool
    waypoint_index: int
    q_current: np.ndarray
    q_trial_initial: np.ndarray
    last_successful_q: Optional[np.ndarray]
    previous_action: np.ndarray
    mde: float
    moe: float
    target_step: int
    first_decision_done: bool = False


class MPDIKTrajectoryEnv(_MPDIKEnvBase):
    """Trajectory tracking: 400 waypoints/trajectory, each a multi-cycle MPDIK target (9.2)."""

    def __init__(
        self,
        dataset_root: Union[str, Path],
        config: Optional[MPDIKFullConfig] = None,
        model_context: Optional[ModelContext] = None,
        *,
        validation_authorized: bool = False,
    ) -> None:
        super().__init__(model_context=model_context, config=config)
        self.dataset = DatasetV2(
            Path(dataset_root),
            split=self.config.environment.split,
            training_mode=self.config.environment.training_mode,
            validation_authorized=validation_authorized,
        )
        self._trial_ids = self.dataset.trial_ids()
        if not self._trial_ids:
            raise EnvironmentError_(f"split {self.dataset.split!r} contains no trials")

        from srpdik.dls.locked_config import load_locked_dls_config

        self._dls_config = load_locked_dls_config()
        self.recovery_policy = self.config.environment.recovery_policy
        self._state: Optional[_TrajectoryEpisodeState] = None

    @property
    def horizon(self) -> int:
        return self.config.environment.trajectory_horizon

    def _burn_in(self, trial: TrialRecord, targets: TrajectoryTargets, start_waypoint: int) -> np.ndarray:
        """Locked-DLS prefix burn-in from the trial's true ``q_initial`` (never a reference read)."""
        q = trial.q_initial.copy()
        for k in range(start_waypoint):
            target_position, target_rotation = targets.target(k)
            result = solve_dls_until_converged(
                self.model_context, q, target_position, target_rotation, self._dls_config
            )
            q = result.q_solution if np.all(np.isfinite(result.q_solution)) else q
        return q

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        options = options or {}
        rng = (
            np.random.default_rng(derive_seed("srpdik.mpdik.trajectory.reset", seed))
            if seed is not None
            else self.np_random
        )

        trial_id = options.get("trial_id")
        if trial_id is None:
            trial_id = self._trial_ids[int(rng.integers(len(self._trial_ids)))]
        trial = self.dataset.trial(trial_id)
        targets = self.dataset.trajectory(trial.trajectory_id)

        horizon = int(options.get("horizon", self.horizon))
        horizon = max(1, min(horizon, targets.num_waypoints))
        max_start = max(0, targets.num_waypoints - horizon)
        start_waypoint = int(options.get("start_waypoint", 0))
        start_waypoint = max(0, min(start_waypoint, max_start))

        q_current = (
            trial.q_initial.copy() if start_waypoint == 0
            else self._burn_in(trial, targets, start_waypoint)
        )

        mde, moe = new_target_minima()
        self._state = _TrajectoryEpisodeState(
            trial=trial,
            targets=targets,
            start_waypoint=start_waypoint,
            horizon=horizon,
            is_true_trial_start=(start_waypoint == 0),
            waypoint_index=start_waypoint,
            q_current=q_current,
            q_trial_initial=trial.q_initial.copy(),
            last_successful_q=None,
            previous_action=_ZERO_ACTION.copy(),
            mde=mde,
            moe=moe,
            target_step=0,
        )

        target_position, target_rotation = targets.target(start_waypoint)
        observation, de, oe = self._build_observation(
            q_current, self._state.previous_action, target_position, target_rotation,
            target_step=0, is_initial_state=self._state.is_true_trial_start,
        )
        info = {
            "trial_id": trial.trial_id,
            "trajectory_id": trial.trajectory_id,
            "difficulty": trial.difficulty,
            "split": self.dataset.split,
            "start_waypoint": start_waypoint,
            "horizon": horizon,
            "is_true_trial_start": self._state.is_true_trial_start,
            "recovery_policy": self.recovery_policy,
            "method": METHOD_NAME,
            "observation_schema_version": OBSERVATION_SCHEMA_VERSION,
            "dataset_fingerprint": self.dataset.manifest_fingerprint(),
            "DE": de,
            "OE": oe,
        }
        return observation, info

    def step(self, action):
        if self._state is None:
            raise EnvironmentError_("step() called before reset()")
        state = self._state
        is_initial_state = state.is_true_trial_start and not state.first_decision_done
        target_position, target_rotation = state.targets.target(state.waypoint_index)

        try:
            result = run_mpdik_cycle(
                self.model_context,
                self._dls_config,
                q_before=state.q_current,
                action=action,
                target_position=target_position,
                target_rotation=target_rotation,
                mde_prev=state.mde,
                moe_prev=state.moe,
                target_step=state.target_step,
                max_mpdik_steps_per_target=self.config.reward.max_mpdik_steps_per_target,
                incomplete_tcr=self.config.reward.incomplete_tcr,
            )
        except MPDIKActionError as exc:
            info = {
                "method": METHOD_NAME,
                "fatal": True,
                "fatal_reason": str(exc),
                "is_initial_state": is_initial_state,
                "target_step": state.target_step,
                "current_waypoint": state.waypoint_index,
                "waypoint_completed": False,
                "waypoint_failed": False,
            }
            observation, _de, _oe = self._build_observation(
                state.q_current, state.previous_action, target_position, target_rotation,
                target_step=state.target_step, is_initial_state=is_initial_state,
            )
            return observation, 0.0, False, True, info

        state.first_decision_done = True
        done = result.reward.done
        timed_out = result.reward.timed_out
        waypoint_index_used = state.waypoint_index

        if done or timed_out:
            if done:
                state.last_successful_q = result.q_after_dls.copy()
                next_q = state.last_successful_q
            else:
                # Recovery policy: last_successful_then_trial_initial (prompt 9.2 / 11).
                next_q = (
                    state.last_successful_q.copy()
                    if state.last_successful_q is not None
                    else state.q_trial_initial.copy()
                )
            state.q_current = next_q
            state.waypoint_index += 1
            state.target_step = 0
            state.mde, state.moe = new_target_minima()
            state.previous_action = _ZERO_ACTION.copy()
        else:
            state.q_current = result.q_after_dls
            state.previous_action = result.bounded_action
            state.mde = result.reward.mde_next
            state.moe = result.reward.moe_next
            state.target_step = result.target_step_next

        trajectory_done = state.waypoint_index >= (state.start_waypoint + state.horizon)
        trajectory_exhausted = state.waypoint_index >= state.targets.num_waypoints
        terminated = bool(trajectory_done or trajectory_exhausted)

        if terminated:
            next_target_position, next_target_rotation = target_position, target_rotation
        else:
            next_target_position, next_target_rotation = state.targets.target(state.waypoint_index)

        observation, _de, _oe = self._build_observation(
            state.q_current, state.previous_action, next_target_position, next_target_rotation,
            target_step=state.target_step, is_initial_state=False,
        )
        info = _cycle_info(
            result,
            target_step=result.target_step_next if not (done or timed_out) else 0,
            is_initial_state=is_initial_state,
            current_waypoint=waypoint_index_used,
            waypoint_completed=done,
            waypoint_failed=timed_out,
        )
        info["trial_id"] = state.trial.trial_id
        info["trajectory_id"] = state.trial.trajectory_id
        return observation, float(result.reward.total), terminated, False, info


#: Canonical alias: the primary MPDIK environment is Point-IK training (prompt section 9.1).
MPDIKPPODLSEnv = MPDIKPointIKEnv
