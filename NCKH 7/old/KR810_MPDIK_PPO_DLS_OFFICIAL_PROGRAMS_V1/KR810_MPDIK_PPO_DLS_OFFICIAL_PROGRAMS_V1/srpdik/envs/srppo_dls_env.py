"""The SR-PPO-DLS Gymnasium environment.

One ``step()`` is exactly one waypoint (design eq. 20):

    1 PPO action -> 1 safety decision -> 1 full locked DLS solve -> 1 waypoint.

The solver's internal iterations are recorded in ``info`` and scored by the reward; they are
never PPO steps, and the policy is never consulted between them.

Sequential state (eq. 16): ``q_base,0 = q_initial`` and ``q_base,k = q_state,k-1`` for ``k > 0``,
where ``q_state`` advances under the locked warm-start recovery policy shared with the baseline
chain (``srpdik.envs.recovery``).

**Tracking-window start.** A window beginning mid-trajectory needs a valid ``q_base`` that is
not a protected reference. This implementation uses the design's strategy 2, *locked-DLS prefix
burn-in*: pure warm-start locked DLS is run online from the trial's true ``q_initial`` through
waypoints ``0 .. s-1`` to produce the reset state. The choice is recorded in
``info["reset_strategy"]`` on every step and in the implementation log, because it biases the
reset distribution toward the baseline and must be ablated later against the more expensive
hybrid prefix burn-in (design section 12.2). No dataset ``q_reference`` is read at any point.

**Termination.** ``terminated`` when the window or trajectory is exhausted. ``truncated`` only
for a fatal numerical/configuration condition -- an ordinary DLS failure (stagnation,
max_iterations, joint_limit_failure) continues the episode so propagation and recovery can be
measured.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from srpdik.baseline.cache import BaselineCache
from srpdik.config import EnvConfig, load_env_config
from srpdik.constants import (
    ACTION_DIM,
    MODE_INITIALIZATION,
    MODE_TRACKING,
    OBSERVATION_DIM,
    OBSERVATION_SCHEMA_VERSION,
)
from srpdik.data.dataset_v2 import DatasetV2, TrajectoryTargets, TrialRecord
from srpdik.dls.probe import micro_probe
from srpdik.dls.solver import solve_dls_until_converged
from srpdik.dls.success_tiers import classify_success
from srpdik.envs.recovery import SequentialChain
from srpdik.exceptions import EnvironmentError_
from srpdik.features.observation import ObservationBuilder, StepHistory
from srpdik.kinematics.model_loader import ModelContext, load_model_context
from srpdik.policy.action_projection import map_action_to_seed
from srpdik.policy.reward import compute_paired_reward
from srpdik.policy.safety_filter import select_safe_seed
from srpdik.utils.seeding import derive_seed


@dataclass
class EpisodeSpec:
    """The task an episode was reset to. Carries identity, not content."""

    trial_id: str
    trajectory_id: str
    difficulty: str
    split: str
    start_waypoint: int
    horizon: int
    is_true_trial_start: bool
    reset_strategy: str
    burn_in_waypoints: int
    burn_in_ok: bool

    def as_info(self) -> dict:
        return {
            "trial_id": self.trial_id,
            "trajectory_id": self.trajectory_id,
            "difficulty": self.difficulty,
            "split": self.split,
            "start_waypoint": self.start_waypoint,
            "horizon": self.horizon,
            "is_true_trial_start": self.is_true_trial_start,
            "reset_strategy": self.reset_strategy,
            "burn_in_waypoints": self.burn_in_waypoints,
            "burn_in_ok": self.burn_in_ok,
        }


class SRPPODLSEnv(gym.Env):
    """Gymnasium environment wrapping the locked DLS solver with a residual seed policy."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        dataset_root,
        config: Optional[EnvConfig] = None,
        config_name: str = "base.json",
        model_context: Optional[ModelContext] = None,
        *,
        validation_authorized: bool = False,
    ) -> None:
        super().__init__()
        self.config = config if config is not None else load_env_config(config_name)
        self.model_context = model_context if model_context is not None else load_model_context()

        self.dataset = DatasetV2(
            dataset_root,
            split=self.config.split,
            training_mode=self.config.training_mode,
            validation_authorized=validation_authorized,
        )

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(OBSERVATION_DIM,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(ACTION_DIM,),
            dtype=np.float32,
        )

        self.observation_builder = ObservationBuilder(self.model_context, self.config.observation)
        self.baseline_cache = BaselineCache(
            model_context=self.model_context,
            dls_config=self.config.dls,
            dls_config_hash=self.config.component_hashes["dls"],
            dataset_fingerprint=self.dataset.manifest_fingerprint(),
            split=self.dataset.split,
            success_tiers=self.config.success_tiers,
        )

        self._trial_ids = self.dataset.trial_ids()
        if not self._trial_ids:
            raise EnvironmentError_(f"split {self.dataset.split!r} contains no trials")

        # Episode state, all rebuilt by reset().
        self.spec_: Optional[EpisodeSpec] = None
        self._trial: Optional[TrialRecord] = None
        self._targets: Optional[TrajectoryTargets] = None
        self._history = StepHistory()
        self._hybrid_chain: Optional[SequentialChain] = None
        self._baseline_chain: Optional[SequentialChain] = None
        self._baseline_history = StepHistory()
        self._waypoint_index = 0
        self._steps_taken = 0
        self._previous_hybrid_standard_success = True
        self._closed = False

    # ---- helpers ----------------------------------------------------------------------

    @property
    def horizon(self) -> int:
        return self.config.horizon

    def _mode(self) -> str:
        """Initialization only at ``k == 0`` of a *true* trial start (design section 7.3)."""
        if self._waypoint_index == 0 and self.spec_ is not None and self.spec_.is_true_trial_start:
            return MODE_INITIALIZATION
        return MODE_TRACKING

    def _next_target(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        next_index = self._waypoint_index + 1
        if next_index >= self._targets.num_waypoints:
            return None
        return self._targets.target(next_index)

    def _build_observation(self):
        target_position, target_rotation = self._targets.target(self._waypoint_index)
        q_base = self._hybrid_chain.q_current
        probe = micro_probe(
            self.model_context,
            q_base,
            target_position,
            target_rotation,
            self.config.dls,
            self.config.safety.pose_score,
        )
        observation, diagnostics = self.observation_builder.build(
            q_base,
            target_position,
            target_rotation,
            probe=probe,
            history=self._history,
            waypoint_index=self._waypoint_index,
            num_waypoints=self._targets.num_waypoints,
            is_trial_start=(self._mode() == MODE_INITIALIZATION),
            next_target=self._next_target(),
        )
        return observation, diagnostics, target_position, target_rotation

    def _sample_episode(self, rng: np.random.Generator, options: Optional[dict]) -> EpisodeSpec:
        """Choose a trial and start waypoint deterministically from ``rng``/``options``."""
        options = options or {}
        env_cfg = self.config.environment

        trial_id = options.get("trial_id")
        if trial_id is None:
            trial_id = self._trial_ids[int(rng.integers(len(self._trial_ids)))]
        elif trial_id not in set(self._trial_ids):
            raise EnvironmentError_(f"unknown trial_id {trial_id!r} in split {self.dataset.split!r}")

        trial = self.dataset.trial(trial_id)
        targets = self.dataset.trajectory(trial.trajectory_id)

        episode_kind = options.get("episode_kind", env_cfg["episode_kind"])
        if episode_kind == "mixed":
            ratio = float(env_cfg["initialization_episode_ratio"])
            episode_kind = "initialization" if rng.random() < ratio else "tracking"

        horizon = int(options.get("horizon", self.horizon))
        horizon = max(1, min(horizon, targets.num_waypoints))
        max_start = max(0, targets.num_waypoints - horizon)

        if episode_kind == "initialization":
            start_waypoint = 0
        else:
            requested = options.get("start_waypoint")
            burn_in_budget = int(env_cfg["max_burn_in_waypoints"])
            upper = min(max_start, max(1, burn_in_budget))
            if requested is not None:
                start_waypoint = int(requested)
            elif upper <= 1:
                start_waypoint = 1 if max_start >= 1 else 0
            else:
                start_waypoint = int(rng.integers(1, upper + 1))
            start_waypoint = max(0, min(start_waypoint, max_start))

        return EpisodeSpec(
            trial_id=trial.trial_id,
            trajectory_id=trial.trajectory_id,
            difficulty=trial.difficulty,
            split=self.dataset.split,
            start_waypoint=start_waypoint,
            horizon=horizon,
            is_true_trial_start=(start_waypoint == 0),
            reset_strategy=str(env_cfg["tracking_window_reset_strategy"]),
            burn_in_waypoints=start_waypoint,
            burn_in_ok=True,
        )

    def _burn_in(self, spec: EpisodeSpec, trial: TrialRecord, targets: TrajectoryTargets) -> bool:
        """Advance both chains to ``spec.start_waypoint`` with pure locked warm-start DLS.

        Runs the *same* locked solver the baseline uses, so the hybrid and baseline chains start
        a mid-trajectory window from an identical, legitimately-derived state. Reads no protected
        reference. Returns False if the burn-in hit a non-finite solver state.
        """
        if spec.start_waypoint == 0:
            return True

        for k in range(spec.start_waypoint):
            target_position, target_rotation = targets.target(k)
            result = solve_dls_until_converged(
                self.model_context,
                self._hybrid_chain.q_current,
                target_position,
                target_rotation,
                self.config.dls,
            )
            step = self._hybrid_chain.advance(result)
            if step["non_finite"]:
                return False

            standard_success = bool(classify_success(result, self.config.success_tiers)["standard"])
            self._history.record(
                self._hybrid_chain.q_current,
                standard_success=standard_success,
                iterations=result.iterations,
                position_error_m=result.position_error_m,
                orientation_error_rad=result.orientation_error_rad,
            )
            self._previous_hybrid_standard_success = standard_success

            # The baseline chain is the same pure-DLS run over the prefix, so it stays aligned.
            self._baseline_chain.advance(result)
            self._baseline_history.record(
                self._baseline_chain.q_current,
                standard_success=standard_success,
                iterations=result.iterations,
                position_error_m=result.position_error_m,
                orientation_error_rad=result.orientation_error_rad,
            )
        return True

    # ---- gymnasium API -----------------------------------------------------------------

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        """Reset to a sampled (or explicitly requested) task.

        Deterministic in ``seed``: the same seed and options always produce the same task and
        the same initial observation.
        """
        super().reset(seed=seed)
        rng = (
            np.random.default_rng(derive_seed("srpdik.env.reset", seed))
            if seed is not None
            else self.np_random
        )

        spec = self._sample_episode(rng, options)
        trial = self.dataset.trial(spec.trial_id)
        targets = self.dataset.trajectory(spec.trajectory_id)

        # Fresh state per episode: nothing carries over.
        self._trial = trial
        self._targets = targets
        self._history = StepHistory()
        self._baseline_history = StepHistory()
        self._hybrid_chain = SequentialChain.start(trial.q_initial)
        self._baseline_chain = SequentialChain.start(trial.q_initial)
        self._waypoint_index = spec.start_waypoint
        self._steps_taken = 0
        self._previous_hybrid_standard_success = True

        burn_in_ok = self._burn_in(spec, trial, targets)
        self.spec_ = EpisodeSpec(
            trial_id=spec.trial_id,
            trajectory_id=spec.trajectory_id,
            difficulty=spec.difficulty,
            split=spec.split,
            start_waypoint=spec.start_waypoint,
            horizon=spec.horizon,
            is_true_trial_start=spec.is_true_trial_start,
            reset_strategy=spec.reset_strategy,
            burn_in_waypoints=spec.burn_in_waypoints,
            burn_in_ok=burn_in_ok,
        )

        observation, diagnostics, _, _ = self._build_observation()
        info = {
            "episode": self.spec_.as_info(),
            "mode": self._mode(),
            "waypoint_index": self._waypoint_index,
            "observation_schema_version": OBSERVATION_SCHEMA_VERSION,
            "config_hashes": dict(self.config.component_hashes),
            "dataset_fingerprint": self.dataset.manifest_fingerprint(),
            "observation_diagnostics": {
                "position_error_m": diagnostics.position_error_m,
                "orientation_error_rad": diagnostics.orientation_error_rad,
                "sigma_min": diagnostics.sigma_min,
                "probe_valid": diagnostics.probe_valid,
                "non_finite_repaired": diagnostics.non_finite_repaired,
            },
        }
        return observation, info

    def step(self, action):
        """Run one waypoint: map the action, apply safety, solve, score, advance."""
        if self.spec_ is None:
            raise EnvironmentError_("step() called before reset()")

        mode = self._mode()
        target_position, target_rotation = self._targets.target(self._waypoint_index)
        q_base = self._hybrid_chain.q_current.copy()

        # 1. residual mapping
        mapping = map_action_to_seed(
            self.model_context, q_base, action, mode, self.config.action
        )

        # 2. safety decision
        safety = select_safe_seed(
            self.model_context,
            mapping,
            target_position,
            target_rotation,
            self.config.dls,
            self.config.safety,
        )

        # 3. one full locked DLS solve from the accepted seed
        hybrid = solve_dls_until_converged(
            self.model_context,
            safety.q_seed,
            target_position,
            target_rotation,
            self.config.dls,
        )

        # 4. aligned pure-DLS baseline for the same waypoint, from the baseline chain's own seed
        baseline_seed = self._baseline_chain.q_current.copy()
        baseline_key = self.baseline_cache.make_key(
            trajectory_id=self.spec_.trajectory_id,
            trial_id=self.spec_.trial_id,
            waypoint_id=self._waypoint_index,
            q_base=baseline_seed,
        )
        baseline_record = self.baseline_cache.solve(
            baseline_key, baseline_seed, target_position, target_rotation
        )
        baseline = baseline_record.as_result()

        # 5. paired reward
        hybrid_differences = self._history.joint_differences(hybrid.q_solution)
        baseline_differences = self._baseline_history.joint_differences(baseline.q_solution)
        reward_breakdown = compute_paired_reward(
            baseline=baseline,
            hybrid=hybrid,
            action=mapping.action,
            safety_decision=safety,
            mode=mode,
            reward_config=self.config.reward,
            success_tiers=self.config.success_tiers,
            baseline_differences=baseline_differences,
            hybrid_differences=hybrid_differences,
            history_success_ok=self._previous_hybrid_standard_success,
        )

        # 6. advance both chains under the identical locked recovery policy
        hybrid_step = self._hybrid_chain.advance(hybrid)
        self._baseline_chain.advance(baseline)

        hybrid_standard_success = bool(
            classify_success(hybrid, self.config.success_tiers)["standard"]
        )
        self._history.record(
            self._hybrid_chain.q_current,
            standard_success=hybrid_standard_success,
            iterations=hybrid.iterations,
            position_error_m=hybrid.position_error_m,
            orientation_error_rad=hybrid.orientation_error_rad,
        )
        self._baseline_history.record(
            self._baseline_chain.q_current,
            standard_success=baseline_record.standard_success,
            iterations=baseline.iterations,
            position_error_m=baseline.position_error_m,
            orientation_error_rad=baseline.orientation_error_rad,
        )
        self._previous_hybrid_standard_success = hybrid_standard_success

        # 7. advance the waypoint cursor and decide termination
        self._steps_taken += 1
        self._waypoint_index += 1

        window_done = self._steps_taken >= self.spec_.horizon
        trajectory_done = self._waypoint_index >= self._targets.num_waypoints
        terminated = bool(window_done or trajectory_done)
        # Ordinary DLS failure is NOT truncation: only a non-finite solver state is fatal.
        truncated = bool(hybrid_step["non_finite"])

        info = {
            "episode": self.spec_.as_info(),
            "mode": mode,
            "waypoint_index": self._waypoint_index - 1,
            "reset_strategy": self.spec_.reset_strategy,
            "task_key": baseline_key.as_dict(),
            "safety": safety.as_info(),
            "reward": reward_breakdown.as_info(),
            "hybrid": {
                "success": bool(hybrid.success),
                "standard_success": hybrid_standard_success,
                "iterations": int(hybrid.iterations),
                "position_error_m": float(hybrid.position_error_m),
                "orientation_error_deg": float(hybrid.orientation_error_deg),
                "failure_reason": hybrid.failure_reason,
                "solve_time_ms": float(hybrid.solve_time_ms),
                "minimum_joint_limit_margin": float(hybrid.minimum_joint_limit_margin),
            },
            "baseline": {
                "success": bool(baseline.success),
                "standard_success": bool(baseline_record.standard_success),
                "iterations": int(baseline.iterations),
                "position_error_m": float(baseline.position_error_m),
                "orientation_error_deg": float(baseline.orientation_error_deg),
                "failure_reason": baseline.failure_reason,
            },
            "recovered_from_previous_failure": bool(hybrid_step["recovered"]),
            "non_finite_solver_state": bool(hybrid_step["non_finite"]),
            "baseline_cache": {"hits": self.baseline_cache.hits, "misses": self.baseline_cache.misses},
            "action_projection": {
                "raw_action": mapping.action.tolist(),
                "bounded_action": np.clip(mapping.action, -1.0, 1.0).tolist(),
                "delta_q_raw": mapping.delta_q_raw.tolist(),
                "delta_q": mapping.delta_q.tolist(),
                "q_candidate": mapping.q_candidate.tolist(),
                "q_projected": mapping.q_projected.tolist(),
                "q_seed": safety.q_seed.tolist(),
                "cap_active": bool(mapping.cap_active),
                "beta": float(mapping.beta),
            },
        }

        if terminated or truncated:
            # Emit a final observation for the state actually reached, without stepping past the
            # trajectory end.
            if trajectory_done:
                observation = np.zeros(OBSERVATION_DIM, dtype=np.float32)
                info["terminal_observation_is_placeholder"] = True
            else:
                observation, diagnostics, _, _ = self._build_observation()
        else:
            observation, diagnostics, _, _ = self._build_observation()
            info["observation_diagnostics"] = {
                "position_error_m": diagnostics.position_error_m,
                "orientation_error_rad": diagnostics.orientation_error_rad,
                "sigma_min": diagnostics.sigma_min,
                "probe_valid": diagnostics.probe_valid,
                "non_finite_repaired": diagnostics.non_finite_repaired,
            }

        return observation, float(reward_breakdown.total), terminated, truncated, info

    def close(self):
        self._closed = True
