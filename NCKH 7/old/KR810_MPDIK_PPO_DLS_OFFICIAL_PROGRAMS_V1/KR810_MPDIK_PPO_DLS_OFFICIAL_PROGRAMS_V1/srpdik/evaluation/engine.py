"""The paired sequential evaluator.

One waypoint is exactly one step, and one step is exactly:

    1 PPO action  ->  1 safety decision  ->  1 full locked DLS solve

The solver's internal iterations are never PPO steps and the policy is never consulted between
them. This mirrors ``SRPPODLSEnv.step`` deliberately -- the same locked primitives in the same
order -- but drives the chain directly so a full 400-waypoint trajectory can run with **no reset
anywhere**, which a Gym episode boundary cannot express.

Independent state per method
----------------------------
Every method owns its own :class:`MethodChain`: its own ``SequentialChain`` (so its own
``q_base``), its own ``StepHistory`` (so its own observation history features), and its own
failure/continuity bookkeeping. Nothing crosses between methods. In particular the trained method
is **never** seeded from a pure-DLS solution and vice versa -- that is the whole point of running
``pure_dls`` as its own pass rather than reconstructing it from the hybrid run's baseline arm.

The sequential rule (design eq. 16) is enforced by construction:

- ``k == 0``: ``q_base = trial.q_initial``
- ``k >= 1``: ``q_base = q_solution`` of *this method's own* previous waypoint, folded through the
  shared locked recovery policy (``srpdik.envs.recovery``)

Execution shape
---------------
Waypoints inside one trajectory are serially dependent, so they are never batched. Batching
happens across **independent trials** run in lock-step: at waypoint offset ``t`` every trial in the
cohort is at its own waypoint ``t``, their observations are stacked into one tensor for a single
policy forward pass (the only thing that may use a GPU), and their DLS solves are dispatched to
CPU worker threads. Because each chain's arithmetic depends only on its own state, worker count and
cohort size cannot change any result -- verified by ``tests/test_evaluation_engine.py``.
"""

import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from srpdik.config import EnvConfig
from srpdik.constants import (
    ACTION_DIM,
    MODE_INITIALIZATION,
    MODE_TRACKING,
    NUM_JOINTS,
    OBSERVATION_DIM,
)
from srpdik.data.dataset_v2 import DatasetV2, TrajectoryTargets, TrialRecord
from srpdik.dls.probe import micro_probe
from srpdik.dls.solver import DLSResult, solve_dls_until_converged
from srpdik.envs.recovery import SequentialChain
from srpdik.evaluation.config import (
    METHOD_PURE_DLS,
    METHOD_TRAINED_DETERMINISTIC,
    METHOD_TRAINED_STOCHASTIC,
    METHOD_ZERO_ACTION,
    EvaluationProtocolConfig,
    ProtocolSpec,
)
from srpdik.evaluation.success import (
    evaluate_success,
    joint_step_metrics,
    parse_trajectory_identity,
    partition_for,
)
from srpdik.exceptions import SRPDIKError
from srpdik.features.observation import ObservationBuilder, StepHistory
from srpdik.kinematics.model_loader import ModelContext, load_model_context
from srpdik.policy.action_projection import map_action_to_seed
from srpdik.policy.safety_filter import select_safe_seed
from srpdik.utils.seeding import derive_seed

SATURATION_THRESHOLD = 0.99

#: Methods that need a policy forward pass.
POLICY_METHODS = (METHOD_TRAINED_DETERMINISTIC, METHOD_TRAINED_STOCHASTIC)
#: Methods that go through residual mapping + safety filter (a zero residual still does).
HYBRID_METHODS = (METHOD_ZERO_ACTION, METHOD_TRAINED_DETERMINISTIC, METHOD_TRAINED_STOCHASTIC)


class EvaluationEngineError(SRPDIKError):
    """Raised on a fatal evaluator configuration or state-transition error."""


#: One row of ``waypoint_results.csv``. Flat and explicit: every column is written for every
#: method, with method-inapplicable fields left as NaN/empty rather than omitted, so the table has
#: one stable schema regardless of which methods were run.
WAYPOINT_COLUMNS: Tuple[str, ...] = (
    # identity
    "protocol",
    "seed",
    "checkpoint",
    "method",
    "trial_id",
    "trajectory_id",
    "trajectory_family",
    "shape",
    "anchor_class",
    "orientation_mode",
    "difficulty",
    "difficulty_id",
    "waypoint_index",
    "step_index",
    "partition",
    "waypoint_bin",
    "mode",
    # solve outcome
    "success",
    "solver_strict_success",
    "position_error_m",
    "orientation_error_rad",
    "orientation_error_deg",
    "iterations",
    "solve_time_ms",
    "failure_reason",
    "convergence_reason",
    "non_finite_solution",
    "joint_limit_violation",
    "minimum_joint_limit_margin",
    "sigma_min",
    "condition_number",
    # policy / safety
    "action_norm",
    "action_max_abs",
    "saturated_joints",
    "saturation_rate",
    "action_finite",
    "residual_norm_rad",
    "projection_distance_rad",
    "projection_cap_active",
    "safety_accepted",
    "safety_fallback_used",
    "safety_reason",
    "safety_violation",
    "seed_displacement_rad",
    # continuity
    "delta_q_norm_rad",
    "delta2_q_norm_rad",
    "delta3_q_norm_rad",
    "max_joint_jump_rad",
    "continuity_violation",
    # chain bookkeeping
    "recovered_from_previous_failure",
    "failure_streak_length",
    "runtime_s",
    "policy_inference_time_ms",
)


@dataclass
class EvaluationSample:
    """One evaluated chain: a trial, a contiguous waypoint window, under one protocol.

    The window always starts at ``start_waypoint`` and runs ``horizon`` waypoints with no reset in
    between. For ``full400`` this is the whole trajectory.
    """

    protocol: str
    trial_id: str
    trajectory_id: str
    trajectory_family: str
    difficulty: str
    difficulty_id: int
    start_waypoint: int
    horizon: int
    num_waypoints: int

    @property
    def waypoint_indices(self) -> range:
        return range(self.start_waypoint, self.start_waypoint + self.horizon)

    @property
    def sample_key(self) -> str:
        """Stable identity of the paired sample -- identical across every method."""
        return f"{self.protocol}|{self.trial_id}|{self.start_waypoint}|{self.horizon}"

    def as_dict(self) -> dict:
        return {
            "protocol": self.protocol,
            "trial_id": self.trial_id,
            "trajectory_id": self.trajectory_id,
            "trajectory_family": self.trajectory_family,
            "difficulty": self.difficulty,
            "difficulty_id": self.difficulty_id,
            "start_waypoint": self.start_waypoint,
            "horizon": self.horizon,
            "num_waypoints": self.num_waypoints,
            "sample_key": self.sample_key,
        }


def plan_samples(
    dataset: DatasetV2,
    protocol: ProtocolSpec,
    *,
    trial_limit: Optional[int] = None,
    trajectory_limit: Optional[int] = None,
    trial_ids: Optional[Sequence[str]] = None,
) -> List[EvaluationSample]:
    """Deterministically enumerate the samples for one protocol.

    Enumeration is by sorted trial id -- no RNG. Two runs of the same protocol over the same
    dataset always produce byte-identical sample lists, which is what makes the paired comparison
    and the bootstrap reproducible. ``trajectory_limit`` keeps whole trajectories (all their
    trials) rather than slicing across them, so a limited run is still a valid paired design.
    """
    trials: List[TrialRecord] = sorted(dataset.trials(), key=lambda record: record.trial_id)
    if trial_ids is not None:
        wanted = set(trial_ids)
        trials = [record for record in trials if record.trial_id in wanted]
        missing = wanted - {record.trial_id for record in trials}
        if missing:
            raise EvaluationEngineError(
                f"requested trial id(s) not present in split {dataset.split!r}: {sorted(missing)}"
            )
    if trajectory_limit is not None:
        keep = sorted({record.trajectory_id for record in trials})[: int(trajectory_limit)]
        allowed = set(keep)
        trials = [record for record in trials if record.trajectory_id in allowed]
    if trial_limit is not None:
        trials = trials[: int(trial_limit)]

    samples: List[EvaluationSample] = []
    for record in trials:
        targets = dataset.trajectory(record.trajectory_id)
        total = targets.num_waypoints
        start = max(0, int(protocol.window_start_waypoint))
        horizon = min(int(protocol.horizon), total - start)
        if horizon <= 0:
            continue
        samples.append(
            EvaluationSample(
                protocol=protocol.name,
                trial_id=record.trial_id,
                trajectory_id=record.trajectory_id,
                trajectory_family=record.trajectory_family,
                difficulty=record.difficulty,
                difficulty_id=int(record.difficulty_id),
                start_waypoint=start,
                horizon=horizon,
                num_waypoints=total,
            )
        )
    return samples


@dataclass
class MethodChain:
    """One method's private, independent state for one sample.

    Nothing here is shared with any other method or any other sample. ``chain`` carries the
    warm-start seed (``q_base``), ``history`` carries the observation history features, and the
    ``q_previous*`` fields carry the continuity window.
    """

    method: str
    sample: EvaluationSample
    chain: SequentialChain
    history: StepHistory = field(default_factory=StepHistory)
    q_previous: Optional[np.ndarray] = None
    q_previous_2: Optional[np.ndarray] = None
    q_previous_3: Optional[np.ndarray] = None
    step_index: int = 0
    failure_streak: int = 0
    longest_failure_streak: int = 0
    previous_success: bool = True
    finished: bool = False

    @classmethod
    def start(cls, method: str, sample: EvaluationSample, q_initial: np.ndarray) -> "MethodChain":
        return cls(
            method=method,
            sample=sample,
            chain=SequentialChain.start(q_initial),
        )

    @property
    def waypoint_index(self) -> int:
        return self.sample.start_waypoint + self.step_index

    @property
    def q_base(self) -> np.ndarray:
        return self.chain.q_current

    def note_solution(self, q_solution: Optional[np.ndarray]) -> None:
        """Roll the continuity window forward by one waypoint."""
        self.q_previous_3 = self.q_previous_2
        self.q_previous_2 = self.q_previous
        self.q_previous = (
            np.asarray(q_solution, dtype=np.float64).copy() if q_solution is not None else None
        )


@dataclass
class _PendingSolve:
    """Everything computed before the DLS solve, carried across the batched policy boundary."""

    chain: MethodChain
    target_position: np.ndarray
    target_rotation: np.ndarray
    mode: str
    q_base: np.ndarray
    observation: Optional[np.ndarray] = None
    action: Optional[np.ndarray] = None
    q_seed: Optional[np.ndarray] = None
    mapping = None
    safety = None
    policy_inference_time_ms: float = float("nan")


class PolicyRunner:
    """Batched, deterministic policy inference across independent trials.

    The only component permitted to use a GPU. A single ``predict`` call over a stacked batch of
    observations from *different* trials is mathematically identical to one call per trial, because
    the actor is a feed-forward MLP with no cross-batch coupling -- verified against the serial
    path in the test suite. Stochastic sampling is seeded per ``(trial, waypoint)`` so even the
    diagnostic arm is reproducible.
    """

    def __init__(self, model, normalizer, *, deterministic: bool = True) -> None:
        self.model = model
        self.normalizer = normalizer
        self.deterministic = bool(deterministic)
        self.forward_calls = 0
        self.observations_scored = 0
        self.total_inference_s = 0.0

    def _normalize(self, observations: np.ndarray) -> np.ndarray:
        if self.normalizer is None:
            return observations
        with self.normalizer.frozen():
            return self.normalizer.normalize(observations, update=False)

    def predict_batch(
        self, observations: Sequence[np.ndarray], keys: Sequence[Tuple[str, int]]
    ) -> Tuple[np.ndarray, float]:
        """One forward pass over a batch of observations from independent trials."""
        if not observations:
            return np.zeros((0, ACTION_DIM), dtype=np.float32), 0.0
        stacked = np.asarray(np.stack(observations), dtype=np.float64)
        normalized = self._normalize(stacked)

        started = time.perf_counter()
        if self.deterministic:
            actions, _ = self.model.predict(
                np.asarray(normalized, dtype=np.float32), deterministic=True
            )
        else:
            import torch

            # Seeded per batch from the stable (trial, waypoint) keys, so the sampled arm is
            # reproducible and independent of cohort composition ordering.
            material = "|".join(f"{trial}:{waypoint}" for trial, waypoint in keys)
            torch.manual_seed(
                derive_seed("srpdik.evaluation.stochastic", material) % (2**31 - 1)
            )
            actions, _ = self.model.predict(
                np.asarray(normalized, dtype=np.float32), deterministic=False
            )
        elapsed = time.perf_counter() - started

        self.forward_calls += 1
        self.observations_scored += len(observations)
        self.total_inference_s += elapsed
        actions = np.asarray(actions, dtype=np.float64).reshape(len(observations), ACTION_DIM)
        return actions, elapsed

    def profile(self) -> dict:
        return {
            "forward_calls": self.forward_calls,
            "observations_scored": self.observations_scored,
            "total_inference_s": self.total_inference_s,
            "mean_batch_size": (
                self.observations_scored / self.forward_calls if self.forward_calls else 0.0
            ),
            "deterministic": self.deterministic,
        }


class PairedEvaluator:
    """Runs a set of samples through a set of methods, one waypoint at a time.

    Each ``(method, sample)`` pair gets its own :class:`MethodChain`. Methods are executed in
    separate passes so a method's chain can never observe another's; within a pass, trials advance
    in lock-step cohorts so their policy forwards can be batched.
    """

    def __init__(
        self,
        dataset: DatasetV2,
        env_config: EnvConfig,
        protocol_config: EvaluationProtocolConfig,
        *,
        model_context: Optional[ModelContext] = None,
        policy_batch_size: int = 1,
        dls_workers: int = 1,
    ) -> None:
        self.dataset = dataset
        self.env_config = env_config
        self.protocol_config = protocol_config
        self.model_context = model_context if model_context is not None else load_model_context()
        self.observation_builder = ObservationBuilder(
            self.model_context, env_config.observation
        )
        self.policy_batch_size = max(1, int(policy_batch_size))
        self.dls_workers = max(1, int(dls_workers))
        self._targets_cache: Dict[str, TrajectoryTargets] = {}
        self._trial_cache: Dict[str, TrialRecord] = {}
        self.solve_count = 0
        self.total_solve_s = 0.0
        self.total_observation_s = 0.0
        self.total_safety_s = 0.0

    # ---- dataset helpers -------------------------------------------------------------

    def _targets(self, trajectory_id: str) -> TrajectoryTargets:
        if trajectory_id not in self._targets_cache:
            self._targets_cache[trajectory_id] = self.dataset.trajectory(trajectory_id)
        return self._targets_cache[trajectory_id]

    def _trial(self, trial_id: str) -> TrialRecord:
        if trial_id not in self._trial_cache:
            self._trial_cache[trial_id] = self.dataset.trial(trial_id)
        return self._trial_cache[trial_id]

    # ---- per-waypoint pieces ---------------------------------------------------------

    def _mode(self, chain: MethodChain) -> str:
        """Initialization only at waypoint 0 of a true trial start (design section 7.3)."""
        if chain.waypoint_index == 0 and chain.sample.start_waypoint == 0:
            return MODE_INITIALIZATION
        return MODE_TRACKING

    def _next_target(
        self, targets: TrajectoryTargets, waypoint_index: int
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        following = waypoint_index + 1
        if following >= targets.num_waypoints:
            return None
        return targets.target(following)

    def _build_observation(self, chain: MethodChain) -> np.ndarray:
        targets = self._targets(chain.sample.trajectory_id)
        waypoint_index = chain.waypoint_index
        target_position, target_rotation = targets.target(waypoint_index)
        probe = micro_probe(
            self.model_context,
            chain.q_base,
            target_position,
            target_rotation,
            self.env_config.dls,
            self.env_config.safety.pose_score,
        )
        observation, _ = self.observation_builder.build(
            chain.q_base,
            target_position,
            target_rotation,
            probe=probe,
            history=chain.history,
            waypoint_index=waypoint_index,
            num_waypoints=targets.num_waypoints,
            is_trial_start=(self._mode(chain) == MODE_INITIALIZATION),
            next_target=self._next_target(targets, waypoint_index),
        )
        return observation

    def _solve(
        self, q_seed: np.ndarray, target_position: np.ndarray, target_rotation: np.ndarray
    ) -> DLSResult:
        return solve_dls_until_converged(
            self.model_context,
            q_seed,
            target_position,
            target_rotation,
            self.env_config.dls,
        )

    def _dispatch_solves(self, pending: Sequence[_PendingSolve]) -> List[DLSResult]:
        """Run a cohort's DLS solves, optionally across CPU worker threads.

        Each solve allocates its own ``MjData`` from the shared read-only ``MjModel``, so threads
        never touch shared mutable solver state. Results are returned in the input order, so the
        worker count cannot change any chain's outcome.
        """
        started = time.perf_counter()
        if self.dls_workers == 1 or len(pending) == 1:
            results = [
                self._solve(item.q_seed, item.target_position, item.target_rotation)
                for item in pending
            ]
        else:
            workers = min(self.dls_workers, len(pending))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(
                    pool.map(
                        lambda item: self._solve(
                            item.q_seed, item.target_position, item.target_rotation
                        ),
                        pending,
                    )
                )
        self.total_solve_s += time.perf_counter() - started
        self.solve_count += len(pending)
        return results

    # ---- the row -----------------------------------------------------------------------

    def _build_row(
        self,
        item: _PendingSolve,
        result: DLSResult,
        *,
        seed: int,
        checkpoint: str,
        runtime_s: float,
        recovered: bool,
    ) -> dict:
        config = self.protocol_config
        chain = item.chain
        sample = chain.sample
        identity = parse_trajectory_identity(sample.trajectory_id, sample.trajectory_family)
        waypoint_index = chain.waypoint_index

        orientation_deg = float(result.orientation_error_deg)
        success = evaluate_success(
            result.position_error_m,
            orientation_deg,
            position_tolerance_m=config.position_tolerance_m,
            orientation_tolerance_deg=config.orientation_tolerance_deg,
            require_finite=config.require_finite,
        )

        action = item.action
        finite_action = action is not None and bool(np.all(np.isfinite(action)))
        if action is not None and finite_action:
            absolute = np.abs(np.asarray(action, dtype=np.float64))
            saturated = int(np.sum(absolute >= SATURATION_THRESHOLD))
            action_norm = float(np.linalg.norm(absolute))
            action_max = float(np.max(absolute))
        else:
            saturated = 0
            action_norm = float("nan") if action is not None else 0.0
            action_max = float("nan") if action is not None else 0.0

        safety = item.safety
        mapping = item.mapping
        non_finite = not bool(np.all(np.isfinite(result.q_solution)))

        continuity = joint_step_metrics(
            result.q_solution if not non_finite else None,
            chain.q_previous,
            chain.q_previous_2,
            chain.q_previous_3,
        )
        jump = continuity["max_joint_jump_rad"]
        delta_norm = continuity["delta_q_norm_rad"]
        continuity_violation = bool(
            (math.isfinite(jump) and jump > config.max_joint_jump_rad)
            or (math.isfinite(delta_norm) and delta_norm > config.max_delta_norm_rad)
        )

        # A safety violation is an *unsafe seed reaching the solver*, which the filter exists to
        # prevent: a rejection that correctly fell back is the filter working, not a violation.
        safety_violation = bool(
            safety is not None
            and not safety.accepted
            and not safety.fallback_used
        )

        return {
            "protocol": sample.protocol,
            "seed": seed,
            "checkpoint": checkpoint,
            "method": chain.method,
            "trial_id": sample.trial_id,
            "trajectory_id": sample.trajectory_id,
            "trajectory_family": identity.family,
            "shape": identity.shape,
            "anchor_class": identity.anchor_class,
            "orientation_mode": identity.orientation_mode,
            "difficulty": sample.difficulty,
            "difficulty_id": sample.difficulty_id,
            "waypoint_index": waypoint_index,
            "step_index": chain.step_index,
            "partition": partition_for(waypoint_index, config),
            "waypoint_bin": config.bin_for(waypoint_index) or "",
            "mode": item.mode,
            "success": success,
            "solver_strict_success": bool(result.success),
            "position_error_m": float(result.position_error_m),
            "orientation_error_rad": float(result.orientation_error_rad),
            "orientation_error_deg": orientation_deg,
            "iterations": int(result.iterations),
            "solve_time_ms": float(result.solve_time_ms),
            "failure_reason": result.failure_reason or "",
            "convergence_reason": result.failure_reason or "converged",
            "non_finite_solution": non_finite,
            "joint_limit_violation": bool(result.joint_limit_violation),
            "minimum_joint_limit_margin": float(result.minimum_joint_limit_margin),
            "sigma_min": float(result.sigma_min),
            "condition_number": float(result.condition_number),
            "action_norm": action_norm,
            "action_max_abs": action_max,
            "saturated_joints": saturated,
            "saturation_rate": saturated / float(ACTION_DIM),
            "action_finite": bool(finite_action) if action is not None else True,
            "residual_norm_rad": (
                float(np.linalg.norm(mapping.delta_q)) if mapping is not None else 0.0
            ),
            "projection_distance_rad": (
                float(mapping.projection_distance) if mapping is not None else 0.0
            ),
            "projection_cap_active": bool(mapping.cap_active) if mapping is not None else False,
            "safety_accepted": bool(safety.accepted) if safety is not None else True,
            "safety_fallback_used": bool(safety.fallback_used) if safety is not None else False,
            "safety_reason": str(safety.reason) if safety is not None else "not_applicable",
            "safety_violation": safety_violation,
            "seed_displacement_rad": (
                float(safety.seed_displacement) if safety is not None else 0.0
            ),
            "delta_q_norm_rad": delta_norm,
            "delta2_q_norm_rad": continuity["delta2_q_norm_rad"],
            "delta3_q_norm_rad": continuity["delta3_q_norm_rad"],
            "max_joint_jump_rad": jump,
            "continuity_violation": continuity_violation,
            "recovered_from_previous_failure": bool(recovered),
            "failure_streak_length": chain.failure_streak,
            "runtime_s": float(runtime_s),
            "policy_inference_time_ms": item.policy_inference_time_ms,
        }

    # ---- the pass ----------------------------------------------------------------------

    def run_method(
        self,
        method: str,
        samples: Sequence[EvaluationSample],
        *,
        seed: int,
        checkpoint: str = "",
        policy: Optional[PolicyRunner] = None,
        progress: Optional[Callable[[int, int], None]] = None,
    ) -> List[dict]:
        """Run every sample through one method. Returns one row per (sample, waypoint)."""
        if method in POLICY_METHODS and policy is None:
            raise EvaluationEngineError(f"method {method!r} requires a policy runner")
        if not samples:
            return []

        rows: List[dict] = []
        cohort_size = self.policy_batch_size if method in POLICY_METHODS else max(
            1, self.dls_workers
        )
        total = len(samples)
        done = 0

        for offset in range(0, total, cohort_size):
            cohort = samples[offset : offset + cohort_size]
            chains = [
                MethodChain.start(method, sample, self._trial(sample.trial_id).q_initial)
                for sample in cohort
            ]
            max_horizon = max(chain.sample.horizon for chain in chains)

            for _ in range(max_horizon):
                active = [chain for chain in chains if not chain.finished]
                if not active:
                    break

                # --- observations (CPU) -------------------------------------------------
                started = time.perf_counter()
                pending: List[_PendingSolve] = []
                for chain in active:
                    targets = self._targets(chain.sample.trajectory_id)
                    target_position, target_rotation = targets.target(chain.waypoint_index)
                    item = _PendingSolve(
                        chain=chain,
                        target_position=target_position,
                        target_rotation=target_rotation,
                        mode=self._mode(chain),
                        q_base=np.asarray(chain.q_base, dtype=np.float64).copy(),
                    )
                    if method != METHOD_PURE_DLS:
                        item.observation = self._build_observation(chain)
                    pending.append(item)
                self.total_observation_s += time.perf_counter() - started

                # --- one batched policy forward across independent trials (GPU-capable) ---
                if method in POLICY_METHODS:
                    keys = [
                        (item.chain.sample.trial_id, item.chain.waypoint_index)
                        for item in pending
                    ]
                    actions, elapsed = policy.predict_batch(
                        [item.observation for item in pending], keys
                    )
                    per_item_ms = (elapsed / max(1, len(pending))) * 1000.0
                    for item, action in zip(pending, actions):
                        item.action = np.asarray(action, dtype=np.float64)
                        item.policy_inference_time_ms = per_item_ms
                elif method == METHOD_ZERO_ACTION:
                    for item in pending:
                        item.action = np.zeros(ACTION_DIM, dtype=np.float64)
                        item.policy_inference_time_ms = 0.0

                # --- residual mapping + safety (CPU) -------------------------------------
                started = time.perf_counter()
                for item in pending:
                    if method == METHOD_PURE_DLS:
                        item.q_seed = item.q_base
                        continue
                    mapping = map_action_to_seed(
                        self.model_context,
                        item.q_base,
                        item.action,
                        item.mode,
                        self.env_config.action,
                    )
                    safety = select_safe_seed(
                        self.model_context,
                        mapping,
                        item.target_position,
                        item.target_rotation,
                        self.env_config.dls,
                        self.env_config.safety,
                    )
                    item.mapping = mapping
                    item.safety = safety
                    item.q_seed = safety.q_seed
                self.total_safety_s += time.perf_counter() - started

                # --- one full locked DLS solve per chain (CPU workers) -------------------
                wall_started = time.perf_counter()
                results = self._dispatch_solves(pending)
                per_item_runtime = (time.perf_counter() - wall_started) / max(1, len(pending))

                # --- fold results back into each chain's own private state ---------------
                for item, result in zip(pending, results):
                    chain = item.chain
                    success = evaluate_success(
                        result.position_error_m,
                        result.orientation_error_deg,
                        position_tolerance_m=self.protocol_config.position_tolerance_m,
                        orientation_tolerance_deg=self.protocol_config.orientation_tolerance_deg,
                        require_finite=self.protocol_config.require_finite,
                    )
                    recovered = bool((not chain.previous_success) and success)
                    if success:
                        chain.failure_streak = 0
                    else:
                        chain.failure_streak += 1
                        chain.longest_failure_streak = max(
                            chain.longest_failure_streak, chain.failure_streak
                        )

                    rows.append(
                        self._build_row(
                            item,
                            result,
                            seed=seed,
                            checkpoint=checkpoint,
                            runtime_s=per_item_runtime,
                            recovered=recovered,
                        )
                    )

                    # Advance this chain's own state -- never any other chain's.
                    chain.note_solution(
                        result.q_solution
                        if np.all(np.isfinite(result.q_solution))
                        else None
                    )
                    chain.chain.advance(result)
                    chain.history.record(
                        chain.chain.q_current,
                        standard_success=success,
                        iterations=result.iterations,
                        position_error_m=result.position_error_m,
                        orientation_error_rad=result.orientation_error_rad,
                    )
                    chain.previous_success = success
                    chain.step_index += 1
                    if chain.step_index >= chain.sample.horizon:
                        chain.finished = True

            done += len(cohort)
            if progress is not None:
                progress(done, total)

        return rows

    def profile(self) -> dict:
        return {
            "dls_solves": self.solve_count,
            "total_solve_s": self.total_solve_s,
            "total_observation_s": self.total_observation_s,
            "total_safety_s": self.total_safety_s,
            "policy_batch_size": self.policy_batch_size,
            "dls_workers": self.dls_workers,
            "mean_solve_ms": (
                (self.total_solve_s / self.solve_count) * 1000.0 if self.solve_count else 0.0
            ),
        }


def verify_zero_action_identity(
    rows: Sequence[dict],
    config: EvaluationProtocolConfig,
    *,
    reference_method: str = METHOD_PURE_DLS,
    zero_method: str = METHOD_ZERO_ACTION,
) -> dict:
    """Assert the zero residual reduces the hybrid path to pure warm-start DLS exactly.

    Compared per ``(protocol, trial, waypoint)``: position error, orientation error and iteration
    count must agree within the locked tolerances. Any mismatch means the residual mapping, the
    safety filter, the policy plumbing or the evaluator itself is wrong, so the caller reports
    ``MODEL_OR_EVALUATOR_INVALID`` instead of scoring the run.
    """

    def key(row: dict) -> Tuple:
        return (row["protocol"], row["trial_id"], row["waypoint_index"])

    reference = {key(row): row for row in rows if row["method"] == reference_method}
    zero = {key(row): row for row in rows if row["method"] == zero_method}

    shared = sorted(set(reference) & set(zero))
    max_position = 0.0
    max_orientation = 0.0
    max_iterations = 0
    mismatches: List[dict] = []

    for item in shared:
        left, right = reference[item], zero[item]
        position = abs(float(left["position_error_m"]) - float(right["position_error_m"]))
        orientation = abs(
            float(left["orientation_error_deg"]) - float(right["orientation_error_deg"])
        )
        iterations = abs(int(left["iterations"]) - int(right["iterations"]))
        max_position = max(max_position, position)
        max_orientation = max(max_orientation, orientation)
        max_iterations = max(max_iterations, iterations)
        if (
            position > config.zero_action_position_tolerance_m
            or orientation > config.zero_action_orientation_tolerance_deg
            or iterations > config.zero_action_iteration_tolerance
        ):
            mismatches.append(
                {
                    "protocol": item[0],
                    "trial_id": item[1],
                    "waypoint_index": item[2],
                    "position_error_diff_m": position,
                    "orientation_error_diff_deg": orientation,
                    "iteration_diff": iterations,
                }
            )

    missing_reference = sorted(set(zero) - set(reference))
    missing_zero = sorted(set(reference) - set(zero))
    return {
        "reference_method": reference_method,
        "zero_action_method": zero_method,
        "num_compared_waypoints": len(shared),
        "max_position_error_diff_m": max_position,
        "max_orientation_error_diff_deg": max_orientation,
        "max_iteration_diff": max_iterations,
        "num_mismatches": len(mismatches),
        "mismatches": mismatches[:50],
        "unpaired_reference_keys": len(missing_reference),
        "unpaired_zero_action_keys": len(missing_zero),
        "identical": len(mismatches) == 0
        and not missing_reference
        and not missing_zero
        and len(shared) > 0,
        "tolerances": {
            "position_m": config.zero_action_position_tolerance_m,
            "orientation_deg": config.zero_action_orientation_tolerance_deg,
            "iterations": config.zero_action_iteration_tolerance,
        },
    }


def verify_paired_sample_identity(rows: Sequence[dict]) -> dict:
    """Confirm every method saw exactly the same samples under exactly the same conditions."""
    methods = sorted({row["method"] for row in rows})
    keys: Dict[str, set] = {}
    conditions: Dict[str, Dict[Tuple, Tuple]] = {}
    for method in methods:
        method_rows = [row for row in rows if row["method"] == method]
        keys[method] = {
            (row["protocol"], row["trial_id"], row["waypoint_index"]) for row in method_rows
        }
        conditions[method] = {
            (row["protocol"], row["trial_id"], row["waypoint_index"]): (
                row["trajectory_id"],
                row["difficulty"],
                row["mode"],
                row["partition"],
                row["step_index"],
            )
            for row in method_rows
        }

    if not methods:
        return {"methods": [], "identical_sample_sets": False, "num_samples": 0}

    reference = keys[methods[0]]
    identical = all(keys[method] == reference for method in methods)
    condition_mismatches = 0
    if identical:
        base = conditions[methods[0]]
        for method in methods[1:]:
            for item, value in conditions[method].items():
                if base.get(item) != value:
                    condition_mismatches += 1
    return {
        "methods": methods,
        "num_samples": len(reference),
        "per_method_counts": {method: len(keys[method]) for method in methods},
        "identical_sample_sets": bool(identical),
        "condition_mismatches": condition_mismatches,
        "ok": bool(identical and condition_mismatches == 0),
    }
