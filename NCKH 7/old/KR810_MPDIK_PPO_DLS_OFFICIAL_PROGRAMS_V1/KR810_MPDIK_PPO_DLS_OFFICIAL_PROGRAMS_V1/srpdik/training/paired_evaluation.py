"""Paired development evaluator (session 3).

Runs the *same* task -- target, trajectory, trial, waypoint window and ``q_initial`` -- through
several action methods and records both arms of every step, so a checkpoint's behaviour can be
compared against pure DLS on identical episodes rather than on two independent draws.

Four methods, three of which actually execute the environment (the fourth, pure locked DLS
warm-start baseline, is recoverable from any of the three runs -- see below):

- **zero_action**: the residual is always the zero vector. By the locked zero-action identity
  (``srpdik.policy.action_projection``), the hybrid chain must reduce to pure warm-start DLS.
- **deterministic_policy**: ``model.predict(..., deterministic=True)`` -- the distribution mean.
- **stochastic_policy**: a sampled action, seeded per (episode, step) so the run is reproducible.
  Used only for exploration diagnostics, never folded into a success/degradation claim.

**Why a fourth method is not run separately.** ``SRPPODLSEnv`` advances a baseline chain
(pure warm-start DLS) alongside the hybrid one, and that baseline chain's seed at waypoint *k* is
its own previous solution -- it never reads the hybrid chain's action or state. So the "pure
locked DLS warm-start baseline" arm is already present, byte-for-byte identical, in the
``baseline`` half of every row this evaluator writes for *any* method. Running a fourth, separate
pass would reproduce exactly those numbers at the cost of another full episode; instead each row
carries both arms, which is the paired comparison the design asks for.

Development split only: the evaluator is built directly from an ``EpisodeSampler``, which
re-asserts ``development`` independently of how the dataset handle was constructed.
"""

import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from srpdik.config import EnvConfig
from srpdik.constants import (
    ACTION_DIM,
    MODE_INITIALIZATION,
    MODE_TRACKING,
    SPLIT_DEVELOPMENT,
    TRIAL_DIFFICULTIES,
)
from srpdik.data.dataset_v2 import DatasetV2
from srpdik.data.split_guard import assert_split_access_allowed
from srpdik.envs.srppo_dls_env import SRPPODLSEnv
from srpdik.exceptions import TrainingConfigError
from srpdik.kinematics.model_loader import ModelContext, load_model_context
from srpdik.training.normalization import ObservationNormalizer
from srpdik.training.ppo_factory import predict_action
from srpdik.training.sampler import EpisodePlan, EpisodeSampler
from srpdik.utils.seeding import derive_seed

METHOD_ZERO_ACTION = "zero_action"
METHOD_DETERMINISTIC = "deterministic_policy"
METHOD_STOCHASTIC = "stochastic_policy"
ALL_METHODS: Sequence[str] = (METHOD_ZERO_ACTION, METHOD_DETERMINISTIC, METHOD_STOCHASTIC)

SATURATION_THRESHOLD = 0.99

#: Columns of ``paired_sample_results.csv`` -- one row per (episode, method, waypoint step).
PAIRED_SAMPLE_COLUMNS = (
    "trial_id",
    "trajectory_id",
    "difficulty",
    "method",
    "episode_index",
    "waypoint_index",
    "step_index",
    "mode",
    "is_initialization",
    "reset_strategy",
    "baseline_standard_success",
    "hybrid_standard_success",
    "baseline_strict_success",
    "hybrid_strict_success",
    "rescue",
    "degradation",
    "baseline_position_error_m",
    "hybrid_position_error_m",
    "baseline_orientation_error_deg",
    "hybrid_orientation_error_deg",
    "baseline_iterations",
    "hybrid_iterations",
    "iteration_delta",
    "baseline_failure_reason",
    "hybrid_failure_reason",
    "action_norm",
    "action_max_abs",
    "saturated_joints",
    "saturation_rate",
    "action_finite",
    "safety_accepted",
    "safety_fallback_used",
    "safety_reason",
    "reward_total",
    "runtime_s",
    "terminated",
    "truncated",
)


def _finite_or_none(value) -> Optional[float]:
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def _build_row(
    plan: EpisodePlan,
    method: str,
    step_index: int,
    action: np.ndarray,
    reward: float,
    info: dict,
    terminated: bool,
    truncated: bool,
    runtime_s: float,
) -> dict:
    hybrid = info.get("hybrid", {})
    baseline = info.get("baseline", {})
    safety = info.get("safety", {})
    mode = info.get("mode")

    action_array = np.asarray(action, dtype=np.float64).reshape(-1)
    finite = bool(np.all(np.isfinite(action_array)))
    absolute = np.abs(action_array) if finite else np.full(ACTION_DIM, np.nan)
    saturated = int(np.sum(absolute >= SATURATION_THRESHOLD)) if finite else 0

    hybrid_iterations = hybrid.get("iterations")
    baseline_iterations = baseline.get("iterations")
    iteration_delta = float("nan")
    if hybrid_iterations is not None and baseline_iterations is not None:
        iteration_delta = float(hybrid_iterations) - float(baseline_iterations)

    hybrid_standard = bool(hybrid.get("standard_success", False))
    baseline_standard = bool(baseline.get("standard_success", False))

    return {
        "trial_id": plan.trial_id,
        "trajectory_id": plan.trajectory_id,
        "difficulty": plan.difficulty,
        "method": method,
        "episode_index": plan.episode_index,
        "waypoint_index": info.get("waypoint_index"),
        "step_index": step_index,
        "mode": mode,
        "is_initialization": mode == MODE_INITIALIZATION,
        "reset_strategy": info.get("reset_strategy"),
        "baseline_standard_success": baseline_standard,
        "hybrid_standard_success": hybrid_standard,
        "baseline_strict_success": bool(baseline.get("success", False)),
        "hybrid_strict_success": bool(hybrid.get("success", False)),
        "rescue": bool((not baseline_standard) and hybrid_standard),
        "degradation": bool(baseline_standard and (not hybrid_standard)),
        "baseline_position_error_m": _finite_or_none(baseline.get("position_error_m")),
        "hybrid_position_error_m": _finite_or_none(hybrid.get("position_error_m")),
        "baseline_orientation_error_deg": _finite_or_none(baseline.get("orientation_error_deg")),
        "hybrid_orientation_error_deg": _finite_or_none(hybrid.get("orientation_error_deg")),
        "baseline_iterations": baseline_iterations,
        "hybrid_iterations": hybrid_iterations,
        "iteration_delta": iteration_delta,
        "baseline_failure_reason": baseline.get("failure_reason"),
        "hybrid_failure_reason": hybrid.get("failure_reason"),
        "action_norm": float(np.linalg.norm(action_array)) if finite else float("nan"),
        "action_max_abs": float(np.max(absolute)) if finite else float("nan"),
        "saturated_joints": saturated,
        "saturation_rate": saturated / float(ACTION_DIM),
        "action_finite": finite,
        "safety_accepted": bool(safety.get("accepted", False)),
        "safety_fallback_used": bool(safety.get("fallback_used", False)),
        "safety_reason": safety.get("reason"),
        "reward_total": _finite_or_none(reward),
        "runtime_s": runtime_s,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        # Full projection vectors for the action-distribution diagnostics; not a CSV column
        # (kept only for in-memory aggregation) so the sample-results table stays flat.
        "_action_projection": info.get("action_projection"),
        "_action_raw": action_array.tolist() if finite else None,
    }


class PairedDevEvaluator:
    """Runs a fixed set of development episodes through multiple action methods."""

    def __init__(
        self,
        dataset_root: Union[str, Path],
        env_config: EnvConfig,
        dataset: DatasetV2,
        *,
        num_episodes: int,
        horizon: int,
        initialization_episode_fraction: float,
        seed: int,
        trajectory_limit: Optional[int] = None,
        trial_limit: Optional[int] = None,
        max_burn_in_waypoints: int = 4,
        balance_difficulties: bool = True,
        model_context: Optional[ModelContext] = None,
        namespace: str = "srpdik.training.paired_evaluation",
    ) -> None:
        assert_split_access_allowed(dataset.split, path=dataset.root, training_mode=True)
        if dataset.split != SPLIT_DEVELOPMENT:
            raise TrainingConfigError(
                f"the paired evaluator may only read {SPLIT_DEVELOPMENT!r}, got {dataset.split!r}"
            )

        self.dataset_root = Path(dataset_root)
        self.env_config = env_config
        self.dataset = dataset
        self.model_context = model_context if model_context is not None else load_model_context()

        self.sampler = EpisodeSampler(
            dataset,
            seed=seed,
            initialization_episode_fraction=initialization_episode_fraction,
            horizon=horizon,
            max_burn_in_waypoints=max_burn_in_waypoints,
            trajectory_limit=trajectory_limit,
            trial_limit=trial_limit,
            balance_difficulties=balance_difficulties,
            stage_id="paired_eval",
            namespace=namespace,
        )
        self.plans: List[EpisodePlan] = self.sampler.plans(num_episodes)

    @property
    def num_episodes(self) -> int:
        return len(self.plans)

    def _make_env(self) -> SRPPODLSEnv:
        return SRPPODLSEnv(
            self.dataset_root, config=self.env_config, model_context=self.model_context
        )

    def _select_action(
        self,
        method: str,
        model,
        normalizer: Optional[ObservationNormalizer],
        observation: np.ndarray,
        plan: EpisodePlan,
        step_index: int,
    ) -> np.ndarray:
        if method == METHOD_ZERO_ACTION:
            return np.zeros(ACTION_DIM, dtype=np.float32)
        if model is None:
            raise TrainingConfigError(f"method {method!r} requires a model")

        obs = observation
        if normalizer is not None:
            with normalizer.frozen():
                obs = normalizer.normalize(obs, update=False)

        if method == METHOD_STOCHASTIC:
            import torch

            torch.manual_seed(
                derive_seed(
                    "srpdik.training.paired_evaluation.stochastic", plan.seed, step_index
                )
                % (2**31 - 1)
            )
            return predict_action(model, obs, deterministic=False)
        if method == METHOD_DETERMINISTIC:
            return predict_action(model, obs, deterministic=True)
        raise TrainingConfigError(f"unknown paired-evaluation method {method!r}")

    def run(
        self,
        model=None,
        *,
        methods: Sequence[str] = ALL_METHODS,
        normalizer: Optional[ObservationNormalizer] = None,
    ) -> List[dict]:
        """Run every plan through every requested method. Returns the flat list of step rows.

        Methods other than ``zero_action`` are silently skipped when ``model`` is ``None`` (there
        is nothing to run them against), so a caller that only wants the zero-action identity
        check can omit the model entirely.
        """
        rows: List[dict] = []
        for plan in self.plans:
            for method in methods:
                if method != METHOD_ZERO_ACTION and model is None:
                    continue
                env = self._make_env()
                try:
                    observation, _ = env.reset(options=plan.as_options())
                    terminated = truncated = False
                    step_index = 0
                    while not (terminated or truncated):
                        action = self._select_action(
                            method, model, normalizer, observation, plan, step_index
                        )
                        started = time.perf_counter()
                        observation, reward, terminated, truncated, info = env.step(action)
                        runtime_s = time.perf_counter() - started
                        rows.append(
                            _build_row(
                                plan,
                                method,
                                step_index,
                                action,
                                reward,
                                info,
                                terminated,
                                truncated,
                                runtime_s,
                            )
                        )
                        step_index += 1
                finally:
                    env.close()
        return rows


def verify_zero_action_identity(rows: Sequence[dict], *, tolerance: float = 1e-9) -> dict:
    """Check that every ``zero_action`` row has ``hybrid == baseline`` within ``tolerance``.

    This is the multi-step, full-episode version of the single-step check the training preflight
    already runs; it exercises the identity across an entire tracking window, including recovery.
    """
    zero_rows = [row for row in rows if row["method"] == METHOD_ZERO_ACTION]
    max_position_diff = 0.0
    max_orientation_diff = 0.0
    max_iteration_diff = 0
    mismatches: List[dict] = []

    for row in zero_rows:
        bp = row.get("baseline_position_error_m")
        hp = row.get("hybrid_position_error_m")
        bo = row.get("baseline_orientation_error_deg")
        ho = row.get("hybrid_orientation_error_deg")
        bi = row.get("baseline_iterations")
        hi = row.get("hybrid_iterations")

        position_diff = abs(float(bp) - float(hp)) if bp is not None and hp is not None else 0.0
        orientation_diff = abs(float(bo) - float(ho)) if bo is not None and ho is not None else 0.0
        iteration_diff = abs(int(bi) - int(hi)) if bi is not None and hi is not None else 0

        max_position_diff = max(max_position_diff, position_diff)
        max_orientation_diff = max(max_orientation_diff, orientation_diff)
        max_iteration_diff = max(max_iteration_diff, iteration_diff)

        if position_diff > tolerance or orientation_diff > tolerance or iteration_diff != 0:
            mismatches.append(row)

    return {
        "num_zero_action_steps": len(zero_rows),
        "max_position_error_diff_m": max_position_diff,
        "max_orientation_error_diff_deg": max_orientation_diff,
        "max_iteration_diff": max_iteration_diff,
        "identical": len(mismatches) == 0,
        "num_mismatches": len(mismatches),
    }


def _percentile_or_nan(values: List[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else float("nan")


def _rmse_or_nan(values: List[float]) -> float:
    return float(np.sqrt(np.mean(np.square(values)))) if values else float("nan")


def _aggregate_group(rows: Sequence[dict]) -> dict:
    if not rows:
        return {"num_steps": 0}
    n = len(rows)

    def frac(key: str) -> float:
        return sum(1 for row in rows if row.get(key)) / n

    position_errors = [r["hybrid_position_error_m"] for r in rows if r.get("hybrid_position_error_m") is not None]
    orientation_errors = [
        r["hybrid_orientation_error_deg"] for r in rows if r.get("hybrid_orientation_error_deg") is not None
    ]
    iteration_deltas = [
        r["iteration_delta"] for r in rows if np.isfinite(r.get("iteration_delta", float("nan")))
    ]
    action_norms = [r["action_norm"] for r in rows if np.isfinite(r.get("action_norm", float("nan")))]

    failure_reasons: Dict[str, int] = {}
    for row in rows:
        reason = row.get("hybrid_failure_reason")
        if reason:
            failure_reasons[reason] = failure_reasons.get(reason, 0) + 1

    safety_reasons: Dict[str, int] = {}
    for row in rows:
        reason = row.get("safety_reason")
        if reason:
            safety_reasons[reason] = safety_reasons.get(reason, 0) + 1

    return {
        "num_steps": n,
        "standard_success_rate": frac("hybrid_standard_success"),
        "strict_success_rate": frac("hybrid_strict_success"),
        "baseline_standard_success_rate": frac("baseline_standard_success"),
        "rescue_rate": frac("rescue"),
        "degradation_rate": frac("degradation"),
        "safety_accept_rate": frac("safety_accepted"),
        "safety_fallback_rate": frac("safety_fallback_used"),
        "action_saturation_rate": float(np.mean([r["saturation_rate"] for r in rows])),
        "mean_action_norm": float(np.mean(action_norms)) if action_norms else float("nan"),
        "median_action_norm": float(np.median(action_norms)) if action_norms else float("nan"),
        "mean_iteration_delta": float(np.mean(iteration_deltas)) if iteration_deltas else float("nan"),
        "median_iteration_delta": float(np.median(iteration_deltas)) if iteration_deltas else float("nan"),
        "position_error_rmse_m": _rmse_or_nan(position_errors),
        "position_error_p95_m": _percentile_or_nan(position_errors, 95),
        "orientation_error_rmse_deg": _rmse_or_nan(orientation_errors),
        "orientation_error_p95_deg": _percentile_or_nan(orientation_errors, 95),
        "failure_reason_distribution": failure_reasons,
        "safety_reason_distribution": safety_reasons,
        "mean_runtime_s": float(np.mean([r["runtime_s"] for r in rows])),
    }


def aggregate_paired_results(rows: Sequence[dict]) -> Dict[str, dict]:
    """Per-method summary, further split by initialization/tracking and by difficulty tier."""
    methods = sorted({row["method"] for row in rows})
    summary: Dict[str, dict] = {}
    for method in methods:
        method_rows = [row for row in rows if row["method"] == method]
        entry = _aggregate_group(method_rows)
        entry["by_mode"] = {
            mode: _aggregate_group([r for r in method_rows if r["mode"] == mode])
            for mode in (MODE_INITIALIZATION, MODE_TRACKING)
            if any(r["mode"] == mode for r in method_rows)
        }
        entry["by_difficulty"] = {
            difficulty: _aggregate_group([r for r in method_rows if r["difficulty"] == difficulty])
            for difficulty in TRIAL_DIFFICULTIES
            if any(r["difficulty"] == difficulty for r in method_rows)
        }
        summary[method] = entry
    return summary
