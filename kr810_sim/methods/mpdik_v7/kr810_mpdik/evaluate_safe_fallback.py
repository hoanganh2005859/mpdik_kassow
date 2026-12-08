"""Deterministic KR810-MPDIK-V7 safe-fallback evaluation on Dataset V5.

This evaluator loads the original trained V7 PPO checkpoint and preserves the locked DLS solver,
20D observation, absolute 7D PPO seed semantics, deterministic policy, sequential waypoint order,
and the maximum of 1000 PPO + full-DLS rescue attempts. It changes only the unresolved-waypoint
fallback policy used during evaluation.

For each waypoint::

    q_waypoint_start = q_seed.copy()
    baseline = one locked full-DLS solve from q_waypoint_start
    if baseline succeeds:
        q_selected = baseline.q_solution
    else:
        keep every finite candidate among:
            - the failed baseline's q_solution,
            - q_waypoint_start,
            - finite failed PPO + full-DLS rescue results.
        run deterministic PPO rescue exactly as in V7.
        if any rescue succeeds:
            q_selected = that successful rescue result immediately
        else:
            q_selected = the finite candidate with the smallest ranking key

The common ranking key is:

    primary   = max(position_error_m / 0.0001,
                    orientation_error_deg / 0.1)
    secondary = position_error_m / 0.0001 + orientation_error_deg / 0.1
    key       = (primary, secondary, tie_break_order)

Tie preference is baseline, then earlier PPO rescue attempt, then q_waypoint_start. Therefore this
variant cannot replace a finite baseline failure with a worse finite rescue failure. The selected
q_solution is propagated once to the next waypoint. Success remains unchanged:

    position_error_m <= 0.0001 AND orientation_error_deg <= 0.1

This is an evaluation-policy variant, not the original V7 training transition policy. Results must
be labelled KR810-MPDIK-V7-SAFE-FALLBACK and kept separate from the original V7 evaluation.
"""

import csv
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from srpdik.dls.locked_config import load_locked_dls_config, locked_config_hash
from srpdik.dls.solver import solve_dls_until_converged
from srpdik.envs.mpdik_ppo_dls_env import execute_rescue_attempt, pose_errors_of
from srpdik.features.mpdik_observation import MPDIKObservationConfig, build_mpdik_observation
from srpdik.kinematics.model_loader import load_model_context
from srpdik.kinematics.quaternion_utils import quaternion_wxyz_to_matrix
from srpdik.mpdik_candidate_ranking import build_rescue_candidate, candidate_is_better
from srpdik.mpdik_config import MPDIKFullConfig, load_mpdik_full_config
from srpdik.mpdik_constants import MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT, METHOD_VERSION, REWARD_SCHEMA_VERSION
from srpdik.policy.mpdik_reward import (
    compute_mpdik_reward,
    initial_best_errors,
    normalized_orientation_error,
    normalized_position_error,
)

from kr810_mpdik.checkpoint import (
    MPDIKCheckpointManifest,
    assert_mpdik_v7_compatible,
    resolve_checkpoint,
)
from kr810_mpdik.dataset_path_resolver import resolve_dataset_path
from kr810_mpdik.dataset_v5_loader import load_dataset_v5
from kr810_mpdik.smoke_guard import assert_subset_requires_smoke, evaluation_scope_fields
from kr810_mpdik.reporting import (
    _rmse,
    build_overall_metrics,
    format_clock_hhmmss,
    format_duration_hhmmss,
    load_source_trajectory_mapping,
    utc_now,
    write_evaluation_reports,
    write_trajectory_solutions_npz,
)

#: V7 spec section 10: valid --waypoint-log modes.
WAYPOINT_LOG_MODES = ("none", "failures", "all")


class EvalProgressLogger:
    """Console progress during evaluation (V7 spec section 10). A read-only observer over the
    same per-waypoint records ``evaluate_trial`` already produces -- never influences DLS,
    candidate ranking, or the reward; printing is guarded by a lock only as cheap insurance (a
    single-process evaluator never actually contends on it).
    """

    def __init__(self, *, total_trials: int, waypoint_log: str = "failures", trajectory_log_every: int = 1):
        if waypoint_log not in WAYPOINT_LOG_MODES:
            raise ValueError(f"waypoint_log must be one of {WAYPOINT_LOG_MODES}, got {waypoint_log!r}")
        self.total_trials = max(1, int(total_trials))
        self.waypoint_log = waypoint_log
        self.trajectory_log_every = max(1, int(trajectory_log_every))
        self.start_time = time.time()
        self.trials_done = 0
        self._lock = threading.Lock()

    def log_waypoint(self, *, trial_display: int, source_trajectory_id: str, record: dict, wall_ms: float) -> None:
        if self.waypoint_log == "none":
            return
        success = bool(record.get("waypoint_success", record.get("success")))
        if self.waypoint_log == "failures" and success:
            return
        status = "OK" if success else "FAIL"
        line = (
            f"[trial {trial_display} | traj {source_trajectory_id} | "
            f"wp {int(record['waypoint_index']):03d}] {status} "
            f"source={record.get('waypoint_source', '')} | "
            f"pos={float(record.get('position_error_mm', float('nan'))):.6f} mm | "
            f"ori={float(record.get('orientation_error_deg', float('nan'))):.6f} deg | "
            f"base_iter={int(record.get('baseline_dls_iterations', 0))} | "
            f"attempts={int(record.get('ppo_attempts_used', 0))} | "
            f"solver={float(record.get('waypoint_total_solver_time_ms', 0.0)):.3f} ms | "
            f"wall={float(wall_ms):.3f} ms"
        )
        with self._lock:
            print(line, flush=True)

    def log_trial(self, *, trial_index: int, source_trajectory_id: str, records: List[dict], trial_elapsed_s: float) -> None:
        self.trials_done += 1
        if self.trials_done % self.trajectory_log_every != 0:
            return
        waypoints_per_trial = len(records)
        succeeded = sum(1 for r in records if r.get("waypoint_success", r.get("success")))
        complete = succeeded == waypoints_per_trial and waypoints_per_trial > 0
        baseline = sum(1 for r in records if r.get("baseline_success"))
        rescued = sum(1 for r in records if r.get("ppo_rescue_success"))
        unresolved = sum(1 for r in records if r.get("ppo_rescue_used") and not r.get("ppo_rescue_success"))
        attempts_failed = [int(r.get("ppo_attempts_used", 0)) for r in records if r.get("ppo_rescue_used")]
        mean_attempts_failed = sum(attempts_failed) / len(attempts_failed) if attempts_failed else 0.0
        pos_rmse = _rmse([float(r["position_error_mm"]) for r in records])
        ori_rmse = _rmse([float(r["orientation_error_deg"]) for r in records])
        total_elapsed = time.time() - self.start_time
        avg_per_trial = total_elapsed / self.trials_done
        remaining = max(0, self.total_trials - self.trials_done)
        eta_clock = format_clock_hhmmss(time.time() + avg_per_trial * remaining)
        line = (
            f"[eval {trial_index + 1}/{self.total_trials} | traj {source_trajectory_id}] "
            f"success={succeeded}/{waypoints_per_trial} | complete={'YES' if complete else 'NO'} | "
            f"baseline={baseline} | rescued={rescued} | unresolved={unresolved} | "
            f"mean_attempts_failed={mean_attempts_failed:.2f} | "
            f"pos_rmse={pos_rmse:.6f} mm | ori_rmse={ori_rmse:.6f} deg | "
            f"elapsed={trial_elapsed_s:.2f} s | total_elapsed={format_duration_hhmmss(total_elapsed)} | "
            f"ETA={eta_clock}"
        )
        with self._lock:
            print(line, flush=True)

PACKAGE_NAME = "kr810_mpdik_v7"
PACKAGE_VERSION = "7.0.0"
SAFE_FALLBACK_EVALUATOR_NAME = "KR810-MPDIK-V7-SAFE-FALLBACK"
SAFE_FALLBACK_EVALUATOR_VERSION = "1.0.0"
SAFE_FALLBACK_METHOD = "KR810-MPDIK-V7-SAFE-FALLBACK-DLS-FIRST-PPO-RESCUE-20D"
SAFE_FALLBACK_METHOD_VERSION = "7.0.0-safe-fallback-eval-v1.0.0"
SAFE_FALLBACK_TRANSITION_POLICY = (
    "dls_first_ppo_rescue_success_else_best_of_baseline_rescue_and_waypoint_start"
)
SAFE_FALLBACK_STEP_PIPELINE = (
    "DLS_baseline_solve_retained_as_finite_candidate_on_failure",
    "PPO_rescue_absolute_seed_proposal",
    "DLS_full_solve",
    "immediate_accept_on_rescue_success",
    "best_finite_fallback_selection",
    "waypoint_transition",
)
SAFE_FALLBACK_STEP_SEMANTICS = (
    "DLS-first baseline. Baseline success is accepted immediately. A finite failed baseline is "
    "retained as a fallback candidate while deterministic PPO rescue runs for up to 1000 "
    "absolute-seed plus full-DLS attempts. Any successful rescue is accepted immediately. If all "
    "rescues fail, select the best finite candidate among the failed baseline, finite rescue "
    "results, and q_waypoint_start using the locked normalized pose-error ranking."
)
SAFE_FALLBACK_AUDIT_FILENAME = "safe_fallback_audit.csv"


def _observation_config_from(config: MPDIKFullConfig) -> MPDIKObservationConfig:
    return MPDIKObservationConfig(
        position_error_scale_m=config.observation.position_error_scale_m,
        target_position_scale_m=config.observation.target_position_scale_m,
        orientation_error_scale_rad=config.observation.orientation_error_scale_rad,
        schema_version=config.observation.schema_version,
        config_hash=config.observation.config_hash,
    )



def _is_finite_candidate(q_solution, position_error_m: float, orientation_error_deg: float) -> bool:
    q = np.asarray(q_solution, dtype=np.float64).reshape(-1)
    return bool(
        q.size == 7
        and np.all(np.isfinite(q))
        and np.isfinite(float(position_error_m))
        and np.isfinite(float(orientation_error_deg))
    )


def _select_best_fallback(candidates):
    """Select ``(source, candidate)`` with the smallest locked candidate ranking key."""
    if not candidates:
        raise RuntimeError("safe fallback requires at least one finite candidate")
    return min(candidates, key=lambda item: item[1].ranking_key())


def _write_safe_fallback_audit(output_dir: Union[str, Path], records: Sequence[dict]) -> Path:
    """Write fields that the original V7 reporting schema does not contain."""
    out = Path(output_dir) / SAFE_FALLBACK_AUDIT_FILENAME
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "trial_index",
        "source_trajectory_id",
        "waypoint_index",
        "waypoint_success",
        "waypoint_source",
        "fallback_selection_used",
        "fallback_selected_source",
        "baseline_candidate_available",
        "baseline_candidate_primary_score",
        "baseline_candidate_secondary_score",
        "best_rescue_candidate_available",
        "best_rescue_candidate_attempt_index",
        "best_rescue_candidate_primary_score",
        "best_rescue_candidate_secondary_score",
        "waypoint_start_candidate_available",
        "waypoint_start_candidate_primary_score",
        "waypoint_start_candidate_secondary_score",
        "selected_candidate_primary_score",
        "selected_candidate_secondary_score",
        "selected_candidate_attempt_index",
        "position_error_mm",
        "orientation_error_deg",
        "ppo_attempts_used",
    )
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            writer.writerow(record)
    return out

def _baseline_success_record(
    *, trial_index, source_trajectory_id, waypoint_index, q_waypoint_start, baseline,
) -> dict:
    selected_candidate = build_rescue_candidate(
        baseline.q_solution,
        baseline.position_error_m,
        baseline.orientation_error_deg,
        attempt_index=0,
    )
    return {
        "trial_index": int(trial_index),
        "source_trajectory_id": source_trajectory_id,
        "waypoint_index": int(waypoint_index),
        "q_waypoint_start": q_waypoint_start.tolist(),
        "baseline_success": True,
        "baseline_dls_iterations": int(baseline.iterations),
        "baseline_position_error_mm": float(baseline.position_error_m) * 1000.0,
        "baseline_orientation_error_deg": float(baseline.orientation_error_deg),
        "ppo_rescue_used": False,
        "ppo_attempts_used": 0,
        "ppo_rescue_success": False,
        "successful_attempt_index": None,
        "q_seed_success": None,
        "q_solution": baseline.q_solution.tolist(),
        "waypoint_success": True,
        "waypoint_source": "baseline_success",
        "best_candidate_attempt_index": None,
        "best_candidate_primary_score": None,
        "q_best_candidate": None,
        "position_error_mm": float(baseline.position_error_m) * 1000.0,
        "orientation_error_deg": float(baseline.orientation_error_deg),
        "non_finite_attempts": 0,
        # kept for downstream code shared with the training-side record shape
        "success": True,
        "non_finite_result": False,
        "position_error_m": float(baseline.position_error_m),
        "dls_iterations": int(baseline.iterations),
        # V6 prompt section 4.7: distinct, unambiguous solve-time fields. A baseline success never
        # opens a rescue, so the rescue-specific fields are all zero/None.
        "baseline_dls_solve_time_ms": float(baseline.solve_time_ms),
        "rescue_last_dls_solve_time_ms": None,
        "rescue_total_dls_solve_time_ms": 0.0,
        "waypoint_total_solver_time_ms": float(baseline.solve_time_ms),
        "dls_solve_time_ms": float(baseline.solve_time_ms),  # back-compat alias
        "dls_failure_reason": "",
        "fallback_selection_used": False,
        "fallback_selected_source": None,
        "baseline_candidate_available": True,
        "baseline_candidate_primary_score": float(selected_candidate.primary_score),
        "baseline_candidate_secondary_score": float(selected_candidate.secondary_score),
        "best_rescue_candidate_available": False,
        "best_rescue_candidate_attempt_index": None,
        "best_rescue_candidate_primary_score": None,
        "best_rescue_candidate_secondary_score": None,
        "waypoint_start_candidate_available": None,
        "waypoint_start_candidate_primary_score": None,
        "waypoint_start_candidate_secondary_score": None,
        "selected_candidate_primary_score": float(selected_candidate.primary_score),
        "selected_candidate_secondary_score": float(selected_candidate.secondary_score),
        "selected_candidate_attempt_index": 0,
    }


def resolve_waypoint(
    model,
    model_context,
    dls_config: dict,
    obs_config: MPDIKObservationConfig,
    *,
    trial_index: int,
    waypoint_index: int,
    source_trajectory_id: str,
    q_seed: np.ndarray,
    target_position: np.ndarray,
    target_quaternion_wxyz: np.ndarray,
    max_attempts: int,
    deterministic: bool = True,
) -> dict:
    """Resolve exactly one waypoint under the full DLS-first-rescue method (V6 spec sections 4-9).

    Returns one record and leaves ``q_seed`` update to the caller via the returned
    ``q_solution``.
    """
    target_rotation = quaternion_wxyz_to_matrix(target_quaternion_wxyz)
    q_waypoint_start = np.asarray(q_seed, dtype=np.float64).copy()

    baseline = solve_dls_until_converged(
        model_context, q_waypoint_start, target_position, target_rotation, dls_config
    )
    if baseline.success:
        return _baseline_success_record(
            trial_index=trial_index, source_trajectory_id=source_trajectory_id,
            waypoint_index=waypoint_index, q_waypoint_start=q_waypoint_start, baseline=baseline,
        )

    # Baseline failed. Unlike original V7 evaluation, retain a finite baseline result as a
    # fallback candidate. Rescue observations and actions remain exactly V7-compatible.
    q_current = q_waypoint_start.copy()
    best_candidate = None  # best finite PPO-rescue failure only; kept for legacy report fields

    de_start, theta_deg_start = pose_errors_of(
        model_context, q_waypoint_start, target_position, target_rotation
    )
    start_candidate = None
    if _is_finite_candidate(q_waypoint_start, de_start, theta_deg_start):
        # q_waypoint_start is evaluated after all PPO attempts on an exact tie.
        start_candidate = build_rescue_candidate(
            q_waypoint_start,
            de_start,
            theta_deg_start,
            attempt_index=int(max_attempts) + 1,
        )

    baseline_candidate = None
    if _is_finite_candidate(
        baseline.q_solution, baseline.position_error_m, baseline.orientation_error_deg
    ):
        # attempt_index=0 gives the finite baseline tie preference over rescue attempts.
        baseline_candidate = build_rescue_candidate(
            baseline.q_solution,
            baseline.position_error_m,
            baseline.orientation_error_deg,
            attempt_index=0,
        )

    # Preserve the V7 reward-state initialization. If a baseline result is non-finite, use the
    # finite q_waypoint_start errors for both anchors rather than injecting NaN/Inf.
    baseline_ep_anchor = (
        normalized_position_error(baseline.position_error_m)
        if baseline_candidate is not None
        else normalized_position_error(de_start)
    )
    baseline_eo_anchor = (
        normalized_orientation_error(baseline.orientation_error_deg)
        if baseline_candidate is not None
        else normalized_orientation_error(theta_deg_start)
    )
    best_ep, best_eo = initial_best_errors(
        ep_start=normalized_position_error(de_start),
        eo_start=normalized_orientation_error(theta_deg_start),
        ep_baseline=baseline_ep_anchor,
        eo_baseline=baseline_eo_anchor,
    )
    non_finite_attempts = 0
    successful_attempt_index: Optional[int] = None
    success_result = None
    attempts_used = 0
    # V6 prompt section 4.7: the rescue's own DLS-solve time, distinct from the baseline's.
    rescue_last_dls_solve_time_ms = 0.0
    rescue_total_dls_solve_time_ms = 0.0

    for attempt_index in range(1, int(max_attempts) + 1):
        observation = build_mpdik_observation(
            model_context, q_current, target_position, target_quaternion_wxyz, config=obs_config,
        )
        action, _ = model.predict(observation, deterministic=bool(deterministic))
        action = np.asarray(action, dtype=np.float64).reshape(-1)

        is_final_attempt = attempt_index >= int(max_attempts)
        outcome = execute_rescue_attempt(
            model_context, dls_config, action, target_position, target_rotation,
        )
        attempts_used = attempt_index
        if outcome.dls_result is not None:
            rescue_last_dls_solve_time_ms = float(outcome.dls_result.solve_time_ms)
            rescue_total_dls_solve_time_ms += rescue_last_dls_solve_time_ms

        if outcome.kind in ("action_non_finite", "result_non_finite"):
            non_finite_attempts += 1
            # current_q, MDE/MOE and the candidate pool are all left untouched (V6 spec 9.8).
            continue

        dls_result = outcome.dls_result
        de = float(dls_result.position_error_m)
        theta_deg = float(dls_result.orientation_error_deg)
        breakdown = compute_mpdik_reward(
            distance_error_m=de, orientation_error_deg=theta_deg,
            best_ep=best_ep, best_eo=best_eo,
            q_eval=dls_result.q_solution, q_waypoint_start=q_waypoint_start,
            joint_lower=model_context.operational_lower_rad,
            joint_upper=model_context.operational_upper_rad,
            timed_out=is_final_attempt,
        )
        best_ep, best_eo = breakdown.best_position_error_next, breakdown.best_orientation_error_next

        if outcome.kind == "success":
            success_result = dls_result
            successful_attempt_index = attempt_index
            break

        # finite_failure
        q_current = np.asarray(dls_result.q_solution, dtype=np.float64).copy()
        candidate = build_rescue_candidate(dls_result.q_solution, de, theta_deg, attempt_index=attempt_index)
        if best_candidate is None or candidate_is_better(candidate, best_candidate):
            best_candidate = candidate

    if success_result is not None:
        selected_candidate = build_rescue_candidate(
            success_result.q_solution,
            success_result.position_error_m,
            success_result.orientation_error_deg,
            attempt_index=int(successful_attempt_index),
        )
        return {
            "trial_index": int(trial_index),
            "source_trajectory_id": source_trajectory_id,
            "waypoint_index": int(waypoint_index),
            "q_waypoint_start": q_waypoint_start.tolist(),
            "baseline_success": False,
            "baseline_dls_iterations": int(baseline.iterations),
            "baseline_position_error_mm": float(baseline.position_error_m) * 1000.0,
            "baseline_orientation_error_deg": float(baseline.orientation_error_deg),
            "ppo_rescue_used": True,
            "ppo_attempts_used": int(attempts_used),
            "ppo_rescue_success": True,
            "successful_attempt_index": int(successful_attempt_index),
            "q_solution": success_result.q_solution.tolist(),
            "waypoint_success": True,
            "waypoint_source": "ppo_rescue_success",
            "best_candidate_attempt_index": int(best_candidate.attempt_index) if best_candidate else None,
            "best_candidate_primary_score": float(best_candidate.primary_score) if best_candidate else None,
            "q_best_candidate": best_candidate.q.tolist() if best_candidate else None,
            "position_error_mm": float(success_result.position_error_m) * 1000.0,
            "orientation_error_deg": float(success_result.orientation_error_deg),
            "non_finite_attempts": int(non_finite_attempts),
            "success": True,
            "non_finite_result": False,
            "position_error_m": float(success_result.position_error_m),
            "dls_iterations": int(success_result.iterations),
            "baseline_dls_solve_time_ms": float(baseline.solve_time_ms),
            "rescue_last_dls_solve_time_ms": rescue_last_dls_solve_time_ms,
            "rescue_total_dls_solve_time_ms": rescue_total_dls_solve_time_ms,
            "waypoint_total_solver_time_ms": (
                float(baseline.solve_time_ms) + rescue_total_dls_solve_time_ms
            ),
            "dls_solve_time_ms": float(baseline.solve_time_ms) + rescue_total_dls_solve_time_ms,
            "dls_failure_reason": "",
            "fallback_selection_used": False,
            "fallback_selected_source": None,
            "baseline_candidate_available": baseline_candidate is not None,
            "baseline_candidate_primary_score": (
                float(baseline_candidate.primary_score) if baseline_candidate else None
            ),
            "baseline_candidate_secondary_score": (
                float(baseline_candidate.secondary_score) if baseline_candidate else None
            ),
            "best_rescue_candidate_available": best_candidate is not None,
            "best_rescue_candidate_attempt_index": (
                int(best_candidate.attempt_index) if best_candidate else None
            ),
            "best_rescue_candidate_primary_score": (
                float(best_candidate.primary_score) if best_candidate else None
            ),
            "best_rescue_candidate_secondary_score": (
                float(best_candidate.secondary_score) if best_candidate else None
            ),
            "waypoint_start_candidate_available": start_candidate is not None,
            "waypoint_start_candidate_primary_score": (
                float(start_candidate.primary_score) if start_candidate else None
            ),
            "waypoint_start_candidate_secondary_score": (
                float(start_candidate.secondary_score) if start_candidate else None
            ),
            "selected_candidate_primary_score": float(selected_candidate.primary_score),
            "selected_candidate_secondary_score": float(selected_candidate.secondary_score),
            "selected_candidate_attempt_index": int(successful_attempt_index),
        }

    # Unresolved: baseline and every rescue attempt failed. Select the best finite fallback among
    # baseline, PPO-rescue failures and q_waypoint_start.
    fallback_candidates = []
    if baseline_candidate is not None:
        fallback_candidates.append(("baseline_finite_fallback", baseline_candidate))
    if best_candidate is not None:
        fallback_candidates.append(("ppo_rescue_best_finite_failure", best_candidate))
    if start_candidate is not None:
        fallback_candidates.append(("waypoint_start_fallback", start_candidate))

    # q_waypoint_start should normally guarantee a finite candidate. Keep an explicit guard so a
    # corrupt/non-finite state fails loudly rather than silently propagating NaN.
    source, selected_candidate = _select_best_fallback(fallback_candidates)
    q_selected = selected_candidate.q
    position_error_m = selected_candidate.position_error_m
    orientation_error_deg = selected_candidate.orientation_error_deg

    return {
        "trial_index": int(trial_index),
        "source_trajectory_id": source_trajectory_id,
        "waypoint_index": int(waypoint_index),
        "q_waypoint_start": q_waypoint_start.tolist(),
        "baseline_success": False,
        "baseline_dls_iterations": int(baseline.iterations),
        "baseline_position_error_mm": float(baseline.position_error_m) * 1000.0,
        "baseline_orientation_error_deg": float(baseline.orientation_error_deg),
        "ppo_rescue_used": True,
        "ppo_attempts_used": int(attempts_used),
        "ppo_rescue_success": False,
        "successful_attempt_index": None,
        "q_solution": np.asarray(q_selected, dtype=np.float64).tolist(),
        "waypoint_success": False,
        "waypoint_source": source,
        "best_candidate_attempt_index": int(best_candidate.attempt_index) if best_candidate else None,
        "best_candidate_primary_score": float(best_candidate.primary_score) if best_candidate else None,
        "q_best_candidate": best_candidate.q.tolist() if best_candidate else None,
        "position_error_mm": float(position_error_m) * 1000.0
        if np.isfinite(position_error_m) else position_error_m,
        "orientation_error_deg": float(orientation_error_deg),
        "non_finite_attempts": int(non_finite_attempts),
        "success": False,
        "non_finite_result": False,
        "position_error_m": float(position_error_m),
        "dls_iterations": int(baseline.iterations),
        "baseline_dls_solve_time_ms": float(baseline.solve_time_ms),
        "rescue_last_dls_solve_time_ms": rescue_last_dls_solve_time_ms,
        "rescue_total_dls_solve_time_ms": rescue_total_dls_solve_time_ms,
        "waypoint_total_solver_time_ms": (
            float(baseline.solve_time_ms) + rescue_total_dls_solve_time_ms
        ),
        "dls_solve_time_ms": float(baseline.solve_time_ms) + rescue_total_dls_solve_time_ms,
        "dls_failure_reason": baseline.failure_reason or "",
        "fallback_selection_used": True,
        "fallback_selected_source": source,
        "baseline_candidate_available": baseline_candidate is not None,
        "baseline_candidate_primary_score": (
            float(baseline_candidate.primary_score) if baseline_candidate else None
        ),
        "baseline_candidate_secondary_score": (
            float(baseline_candidate.secondary_score) if baseline_candidate else None
        ),
        "best_rescue_candidate_available": best_candidate is not None,
        "best_rescue_candidate_attempt_index": (
            int(best_candidate.attempt_index) if best_candidate else None
        ),
        "best_rescue_candidate_primary_score": (
            float(best_candidate.primary_score) if best_candidate else None
        ),
        "best_rescue_candidate_secondary_score": (
            float(best_candidate.secondary_score) if best_candidate else None
        ),
        "waypoint_start_candidate_available": start_candidate is not None,
        "waypoint_start_candidate_primary_score": (
            float(start_candidate.primary_score) if start_candidate else None
        ),
        "waypoint_start_candidate_secondary_score": (
            float(start_candidate.secondary_score) if start_candidate else None
        ),
        "selected_candidate_primary_score": float(selected_candidate.primary_score),
        "selected_candidate_secondary_score": float(selected_candidate.secondary_score),
        "selected_candidate_attempt_index": int(selected_candidate.attempt_index),
    }


def evaluate_trial(
    model,
    model_context,
    dls_config: dict,
    config: MPDIKFullConfig,
    *,
    trial_index: int,
    q_initial: np.ndarray,
    target_positions: np.ndarray,
    target_quaternions_wxyz: np.ndarray,
    waypoint_indices: Sequence[int],
    source_trajectory_id: str = "",
    deterministic: bool = True,
    progress: Optional[EvalProgressLogger] = None,
    max_ppo_attempts: Optional[int] = None,
) -> List[dict]:
    """Evaluate one trial's waypoints in order. Returns one record per waypoint.

    ``Q[k] = record["q_solution"]`` becomes ``q_seed`` for waypoint ``k+1`` -- one-way state
    propagation down the sequence, never a rollback to an earlier waypoint (V6 spec section 1/8).

    ``progress`` (V7 spec section 10) only observes the records this function already produces --
    it never changes which waypoint is visited next, which candidate is selected, or any metric.
    """
    obs_config = _observation_config_from(config)
    configured_max_attempts = int(config.environment.max_ppo_attempts_per_failed_waypoint)
    max_attempts = (
        configured_max_attempts
        if max_ppo_attempts is None
        else int(max_ppo_attempts)
    )
    if max_attempts < 1:
        raise ValueError("max_ppo_attempts must be >= 1")

    q_seed = np.asarray(q_initial, dtype=np.float64).copy()
    records: List[dict] = []
    trial_started = time.perf_counter()

    for waypoint_index in waypoint_indices:
        target_position = np.asarray(target_positions[waypoint_index], dtype=np.float64)
        target_quaternion = np.asarray(target_quaternions_wxyz[waypoint_index], dtype=np.float64)

        waypoint_started = time.perf_counter()
        record = resolve_waypoint(
            model, model_context, dls_config, obs_config,
            trial_index=trial_index, waypoint_index=waypoint_index,
            source_trajectory_id=source_trajectory_id, q_seed=q_seed,
            target_position=target_position, target_quaternion_wxyz=target_quaternion,
            max_attempts=max_attempts, deterministic=deterministic,
        )
        wall_ms = (time.perf_counter() - waypoint_started) * 1000.0
        records.append(record)
        q_seed = np.asarray(record["q_solution"], dtype=np.float64)

        if progress is not None:
            progress.log_waypoint(
                trial_display=trial_index + 1, source_trajectory_id=source_trajectory_id,
                record=record, wall_ms=wall_ms,
            )

    if progress is not None:
        progress.log_trial(
            trial_index=trial_index, source_trajectory_id=source_trajectory_id,
            records=records, trial_elapsed_s=time.perf_counter() - trial_started,
        )

    return records


def evaluate_checkpoint_records(
    model,
    dataset,
    config: MPDIKFullConfig,
    *,
    trials: Optional[Sequence[int]] = None,
    waypoints: Optional[Sequence[int]] = None,
    deterministic: bool = True,
    model_context=None,
    dls_config: Optional[dict] = None,
    trajectory_map: Optional[Dict[int, str]] = None,
    waypoint_log: str = "failures",
    trajectory_log_every: int = 1,
    max_ppo_attempts: Optional[int] = None,
) -> List[dict]:
    """Run deterministic MPDIK-V7 safe-fallback evaluation for an already-loaded model."""
    model_context = model_context if model_context is not None else load_model_context()
    dls_config = dls_config if dls_config is not None else load_locked_dls_config()
    trajectory_map = trajectory_map or {}

    num_trials = int(config.environment.num_trials)
    waypoints_per_trial = int(config.environment.waypoints_per_trial)
    trial_list = list(range(num_trials)) if trials is None else [int(t) for t in trials]
    waypoint_list = (
        list(range(waypoints_per_trial)) if waypoints is None else [int(w) for w in waypoints]
    )
    progress = EvalProgressLogger(
        total_trials=len(trial_list), waypoint_log=waypoint_log, trajectory_log_every=trajectory_log_every,
    )

    records: List[dict] = []
    for trial_index in trial_list:
        records.extend(
            evaluate_trial(
                model,
                model_context,
                dls_config,
                config,
                trial_index=trial_index,
                q_initial=dataset.q_initial[trial_index],
                target_positions=dataset.target_position[trial_index],
                target_quaternions_wxyz=dataset.target_quaternion_wxyz[trial_index],
                waypoint_indices=waypoint_list,
                source_trajectory_id=trajectory_map.get(trial_index, str(trial_index)),
                deterministic=deterministic,
                progress=progress,
                max_ppo_attempts=max_ppo_attempts,
            )
        )
    return records


def evaluate_mpdik(
    checkpoint: Union[str, Path],
    *,
    output_dir: Optional[Union[str, Path]] = None,
    dataset_path: Optional[Union[str, Path]] = None,
    dataset=None,
    config: Optional[MPDIKFullConfig] = None,
    device: str = "cpu",
    deterministic: bool = True,
    trials: Optional[Sequence[int]] = None,
    waypoints: Optional[Sequence[int]] = None,
    smoke: bool = False,
    write_reports: bool = True,
    model_context=None,
    waypoint_log: str = "failures",
    trajectory_log_every: int = 1,
    max_ppo_attempts: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluate one V7 checkpoint with the safe-fallback evaluation policy."""
    from srpdik.training.mpdik_ppo_factory import load_mpdik_ppo

    assert_subset_requires_smoke(trials, waypoints, smoke=smoke)
    scope_fields = evaluation_scope_fields(trials, waypoints, smoke=smoke)

    config = config if config is not None else load_mpdik_full_config()
    config.assert_standard_consistency()
    configured_max_attempts = int(config.environment.max_ppo_attempts_per_failed_waypoint)
    evaluation_max_attempts = (
        configured_max_attempts
        if max_ppo_attempts is None
        else int(max_ppo_attempts)
    )
    if evaluation_max_attempts < 1:
        raise ValueError("max_ppo_attempts must be >= 1")

    if dataset is None:
        dataset = load_dataset_v5(resolve_dataset_path(dataset_path))
    trajectory_map = load_source_trajectory_mapping(dataset.dataset_directory)

    model_path, manifest_path = resolve_checkpoint(checkpoint)
    manifest = MPDIKCheckpointManifest.load(manifest_path)
    assert_mpdik_v7_compatible(
        manifest,
        config=config,
        dataset_npz_sha256=dataset.npz_sha256,
        model_path=model_path,
        require_ppo_config_match=False,
    )

    model = load_mpdik_ppo(model_path, env=None, device=device)

    if write_reports and output_dir is not None:
        Path(output_dir).mkdir(parents=True, exist_ok=True)

    started = time.time()
    records = evaluate_checkpoint_records(
        model,
        dataset,
        config,
        trials=trials,
        waypoints=waypoints,
        deterministic=deterministic,
        model_context=model_context,
        trajectory_map=trajectory_map,
        waypoint_log=waypoint_log,
        trajectory_log_every=trajectory_log_every,
        max_ppo_attempts=evaluation_max_attempts,
    )
    runtime_seconds = time.time() - started

    waypoints_per_trial = int(config.environment.waypoints_per_trial)
    waypoints_expected = waypoints_per_trial if waypoints is None else len(list(waypoints))
    metrics = build_overall_metrics(
        records,
        waypoints_per_trial=waypoints_expected,
        evaluation_runtime_seconds=runtime_seconds,
        trajectory_map=trajectory_map,
    )
    metrics.update(
        {
            "checkpoint_name": model_path.name,
            "checkpoint_path": str(model_path),
            "checkpoint_sha256": manifest.model_sha256,
            "timestep": int(manifest.global_timestep),
            "evaluation_max_ppo_attempts_per_failed_waypoint": int(evaluation_max_attempts),
            "attempt_budget_overridden": bool(evaluation_max_attempts != configured_max_attempts),
            **scope_fields,
        }
    )

    evaluation_manifest = {
        "package": PACKAGE_NAME,
        "package_version": PACKAGE_VERSION,
        "method": SAFE_FALLBACK_METHOD,
        "method_version": SAFE_FALLBACK_METHOD_VERSION,
        "evaluator_name": SAFE_FALLBACK_EVALUATOR_NAME,
        "evaluator_version": SAFE_FALLBACK_EVALUATOR_VERSION,
        "checkpoint_training_method": manifest.method,
        "checkpoint_training_method_version": manifest.method_version,
        "reward_schema_version": REWARD_SCHEMA_VERSION,
        "mpdik_step_semantics": SAFE_FALLBACK_STEP_SEMANTICS,
        "mpdik_step_pipeline": list(SAFE_FALLBACK_STEP_PIPELINE),
        "evaluation_runs_full_mpdik": True,
        "evaluation_policy_differs_from_training_transition": True,
        "safe_fallback_candidate_sources": [
            "failed_baseline_q_solution_if_finite",
            "best_finite_ppo_rescue_failure",
            "q_waypoint_start_if_finite",
        ],
        "safe_fallback_ranking": (
            "lexicographic_min((max(position_error_m/0.0001, orientation_error_deg/0.1), "
            "position_error_m/0.0001 + orientation_error_deg/0.1, tie_break_order))"
        ),
        "dls_solver": "locked DLS solver (configs/dls_locked.json), parameters unchanged from V1-V5",
        "smoke": bool(smoke),
        "smoke_note": (
            "smoke evaluation -- a subset of trials/waypoints, never a research result"
            if smoke
            else ""
        ),
        **scope_fields,
        "deterministic_policy": bool(deterministic),
        "device": str(device),
        "checkpoint_name": model_path.name,
        "checkpoint_model_path": str(model_path),
        "checkpoint_manifest_path": str(manifest_path),
        "checkpoint_model_sha256": manifest.model_sha256,
        "checkpoint_global_timestep": int(manifest.global_timestep),
        "checkpoint_kind": manifest.kind,
        "trials_requested": len(list(trials)) if trials is not None else int(
            config.environment.num_trials
        ),
        "waypoints_per_trial_requested": waypoints_expected,
        "num_trials_in_dataset": int(config.environment.num_trials),
        "waypoints_per_trial_in_dataset": waypoints_per_trial,
        "dls_max_iterations": int(config.reward.dls_max_iterations),
        "checkpoint_configured_max_ppo_attempts_per_failed_waypoint": int(configured_max_attempts),
        "evaluation_max_ppo_attempts_per_failed_waypoint": int(evaluation_max_attempts),
        "attempt_budget_overridden": bool(evaluation_max_attempts != configured_max_attempts),
        "quaternion_convention": config.environment.quaternion_convention,
        "standard_name": config.standard["name"],
        "standard_position_threshold_m": config.standard["position_threshold_m"],
        "standard_position_threshold_mm": config.standard["position_threshold_mm"],
        "standard_orientation_threshold_deg": config.standard["orientation_threshold_deg"],
        "comparison_operator": "<=",
        "success_requires_both": True,
        "dataset_role": "fixed_mpdik_training_and_evaluation_task_set",
        "dls_config_hash": locked_config_hash(),
        "standard_config_hash": config.component_hashes["standard"],
        "reward_config_hash": config.reward.config_hash,
        "ppo_config_hash": manifest.ppo_config_hash,
        "checkpoint_training_transition_policy": config.environment.recovery_policy,
        "trajectory_failure_transition_policy": SAFE_FALLBACK_TRANSITION_POLICY,
        "reproducibility_seed_locked": int(manifest.reproducibility_seed_locked),
        "seed_cli_supported": False,
        "multi_seed_supported": False,
        **dataset.as_dict(),
        "generated_utc": utc_now(),
    }

    result = {
        "records": records,
        "metrics": metrics,
        "manifest": evaluation_manifest,
        "reports": {},
    }
    if write_reports and output_dir is not None:
        result["reports"] = write_evaluation_reports(
            output_dir,
            records,
            waypoints_per_trial=waypoints_expected,
            metrics=metrics,
            manifest=evaluation_manifest,
            trajectory_map=trajectory_map,
        )
        audit_path = _write_safe_fallback_audit(output_dir, records)
        result["reports"][SAFE_FALLBACK_AUDIT_FILENAME] = str(audit_path)
        # Only a full-dataset run (every trial, every waypoint) can populate every solution cell.
        # every (trial, waypoint) cell, so the npz export is only attempted then.
        if trials is None and waypoints is None:
            from kr810_mpdik.reporting import TRAJECTORY_SOLUTIONS_NPZ_FILENAME

            npz_path = write_trajectory_solutions_npz(
                Path(output_dir) / TRAJECTORY_SOLUTIONS_NPZ_FILENAME,
                records,
                num_trials=int(config.environment.num_trials),
                waypoints_per_trial=waypoints_per_trial,
            )
            result["reports"][TRAJECTORY_SOLUTIONS_NPZ_FILENAME] = str(npz_path)
    return result
