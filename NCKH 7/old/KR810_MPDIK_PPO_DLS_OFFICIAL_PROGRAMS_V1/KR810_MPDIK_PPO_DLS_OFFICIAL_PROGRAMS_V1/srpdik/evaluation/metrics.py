"""Metric aggregation over waypoint rows.

Everything here is a pure function of the row list produced by
:class:`srpdik.evaluation.engine.PairedEvaluator`, so a metric can always be recomputed from the
exported ``waypoint_results.csv`` without re-running the evaluation.

Conventions that matter for reading the numbers:

- **Positions are reported in millimetres, orientations in degrees.** The raw rows carry metres and
  both radians and degrees; the summaries convert once, here, so no report has to.
- **Warm start is the headline partition.** Waypoint 0 is a cold start with no warm seed to
  improve, so mixing it into the success rate dilutes exactly the effect being measured. It is
  reported separately and in the ``all_waypoints`` total, never silently folded in.
- **Paired quantities are computed on matched waypoints only.** A candidate/reference difference is
  formed per ``(protocol, trial, waypoint)``, never by differencing two independently-computed
  aggregate means.
- **An empty group yields NaN, not zero.** A rate of 0.0 and "no samples" are different findings.
"""

import collections
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from srpdik.evaluation.config import EvaluationProtocolConfig
from srpdik.evaluation.success import (
    PARTITION_ALL,
    PARTITION_INITIALIZATION,
    PARTITION_WARM_START,
)

NAN = float("nan")

#: The grouping facets reported in ``grouped_summary.csv``.
GROUP_KINDS = ("difficulty", "shape", "orientation_mode", "anchor_class", "trajectory_id")

#: Solver convergence/failure reasons that get their own named counters.
STAGNATION = "stagnation"
MAX_ITERATIONS = "max_iterations"


def _floats(rows: Iterable[dict], column: str) -> np.ndarray:
    values = []
    for row in rows:
        value = row.get(column)
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            values.append(number)
    return np.asarray(values, dtype=np.float64)


def _rate(rows: Sequence[dict], column: str) -> float:
    if not rows:
        return NAN
    return float(sum(1 for row in rows if bool(row.get(column))) / len(rows))


def _count(rows: Sequence[dict], column: str) -> int:
    return int(sum(1 for row in rows if bool(row.get(column))))


def _distribution(values: np.ndarray, scale: float = 1.0) -> Dict[str, float]:
    """mean / median / p95 / max / rmse of a sample, scaled (e.g. metres -> millimetres)."""
    if values.size == 0:
        return {"mean": NAN, "median": NAN, "p95": NAN, "max": NAN, "rmse": NAN, "count": 0}
    scaled = values * float(scale)
    return {
        "mean": float(np.mean(scaled)),
        "median": float(np.median(scaled)),
        "p95": float(np.percentile(scaled, 95)),
        "max": float(np.max(scaled)),
        "rmse": float(np.sqrt(np.mean(np.square(scaled)))),
        "count": int(scaled.size),
    }


def _partition_rows(rows: Sequence[dict], partition: str) -> List[dict]:
    if partition == PARTITION_ALL:
        return list(rows)
    return [row for row in rows if row.get("partition") == partition]


# ---------------------------------------------------------------------------------------
# per-method summary
# ---------------------------------------------------------------------------------------


def success_block(rows: Sequence[dict]) -> Dict[str, float]:
    """Success rates for the three locked partitions plus their sample counts."""
    init = _partition_rows(rows, PARTITION_INITIALIZATION)
    warm = _partition_rows(rows, PARTITION_WARM_START)
    return {
        "waypoint_0_success_rate": _rate(init, "success"),
        "waypoint_0_count": len(init),
        "warm_start_success_rate": _rate(warm, "success"),
        "warm_start_count": len(warm),
        "all_waypoint_success_rate": _rate(rows, "success"),
        "all_waypoint_count": len(rows),
        "solver_strict_success_rate": _rate(rows, "solver_strict_success"),
    }


def accuracy_block(rows: Sequence[dict]) -> Dict[str, float]:
    """Position (mm) and orientation (deg) error distributions."""
    position = _distribution(_floats(rows, "position_error_m"), scale=1000.0)
    orientation = _distribution(_floats(rows, "orientation_error_deg"))
    out = {f"position_{key}_mm": value for key, value in position.items() if key != "count"}
    out["position_sample_count"] = position["count"]
    out.update(
        {f"orientation_{key}_deg": value for key, value in orientation.items() if key != "count"}
    )
    out["orientation_sample_count"] = orientation["count"]
    return out


def dls_block(rows: Sequence[dict]) -> Dict[str, float]:
    """Solver cost and convergence-reason counters."""
    iterations = _distribution(_floats(rows, "iterations"))
    solve_ms = _distribution(_floats(rows, "solve_time_ms"))
    runtime = _distribution(_floats(rows, "runtime_s"))
    reasons = collections.Counter(str(row.get("convergence_reason") or "") for row in rows)
    total = max(1, len(rows))
    return {
        "iterations_mean": iterations["mean"],
        "iterations_median": iterations["median"],
        "iterations_p95": iterations["p95"],
        "iterations_max": iterations["max"],
        "solve_time_ms_mean": solve_ms["mean"],
        "solve_time_ms_median": solve_ms["median"],
        "solve_time_ms_p95": solve_ms["p95"],
        "runtime_s_mean": runtime["mean"],
        "runtime_s_total": float(np.sum(_floats(rows, "runtime_s"))),
        "stagnation_count": int(reasons.get(STAGNATION, 0)),
        "stagnation_rate": reasons.get(STAGNATION, 0) / total,
        "max_iterations_count": int(reasons.get(MAX_ITERATIONS, 0)),
        "max_iterations_rate": reasons.get(MAX_ITERATIONS, 0) / total,
        "non_finite_count": _count(rows, "non_finite_solution"),
        "non_finite_rate": _rate(rows, "non_finite_solution"),
        "joint_limit_violation_count": _count(rows, "joint_limit_violation"),
        "converged_count": int(reasons.get("converged", 0)),
    }


def policy_safety_block(rows: Sequence[dict]) -> Dict[str, float]:
    """Action magnitude, residual size, safety accept/reject/fallback and saturation."""
    action_norm = _distribution(_floats(rows, "action_norm"))
    residual = _distribution(_floats(rows, "residual_norm_rad"))
    projection = _distribution(_floats(rows, "projection_distance_rad"))
    total = max(1, len(rows))
    rejected = sum(1 for row in rows if not bool(row.get("safety_accepted", True)))
    return {
        "action_norm_mean": action_norm["mean"],
        "action_norm_median": action_norm["median"],
        "action_norm_p95": action_norm["p95"],
        "action_norm_max": action_norm["max"],
        "residual_norm_rad_mean": residual["mean"],
        "residual_norm_rad_max": residual["max"],
        "projection_distance_rad_mean": projection["mean"],
        "projection_distance_rad_max": projection["max"],
        "saturation_rate_mean": float(np.mean(_floats(rows, "saturation_rate")))
        if rows
        else NAN,
        "saturated_step_count": int(
            sum(1 for row in rows if int(row.get("saturated_joints") or 0) > 0)
        ),
        "action_non_finite_count": int(
            sum(1 for row in rows if not bool(row.get("action_finite", True)))
        ),
        "safety_accept_rate": _rate(rows, "safety_accepted"),
        "safety_rejection_count": int(rejected),
        "safety_rejection_rate": rejected / total,
        "safety_fallback_count": _count(rows, "safety_fallback_used"),
        "safety_fallback_rate": _rate(rows, "safety_fallback_used"),
        "safety_violation_count": _count(rows, "safety_violation"),
        "safety_violation_rate": _rate(rows, "safety_violation"),
    }


def continuity_block(rows: Sequence[dict]) -> Dict[str, float]:
    """Joint-space smoothness: first/second/third differences and the continuity gate counter."""
    delta = _distribution(_floats(rows, "delta_q_norm_rad"))
    delta2 = _distribution(_floats(rows, "delta2_q_norm_rad"))
    delta3 = _distribution(_floats(rows, "delta3_q_norm_rad"))
    jump = _distribution(_floats(rows, "max_joint_jump_rad"))
    return {
        "delta_q_norm_mean_rad": delta["mean"],
        "delta_q_norm_p95_rad": delta["p95"],
        "delta_q_norm_max_rad": delta["max"],
        "delta2_q_norm_mean_rad": delta2["mean"],
        "delta2_q_norm_max_rad": delta2["max"],
        "delta3_q_norm_mean_rad": delta3["mean"],
        "delta3_q_norm_max_rad": delta3["max"],
        "max_joint_jump_mean_rad": jump["mean"],
        "max_joint_jump_max_rad": jump["max"],
        "continuity_violation_count": _count(rows, "continuity_violation"),
        "continuity_violation_rate": _rate(rows, "continuity_violation"),
    }


def _chain_rows(rows: Sequence[dict]) -> Dict[Tuple[str, str], List[dict]]:
    """Group rows into individual warm-start chains, keyed by (protocol, trial)."""
    chains: Dict[Tuple[str, str], List[dict]] = collections.defaultdict(list)
    for row in rows:
        chains[(row["protocol"], row["trial_id"])].append(row)
    for chain in chains.values():
        chain.sort(key=lambda row: int(row["waypoint_index"]))
    return chains


def failure_block(rows: Sequence[dict]) -> Dict[str, float]:
    """Failure onset, streak length and recovery, computed per chain then averaged.

    ``first_failure_waypoint`` is NaN for a chain that never failed, and such chains are excluded
    from that mean rather than counted as failing at waypoint 0.
    """
    chains = _chain_rows(rows)
    if not chains:
        return {
            "num_chains": 0,
            "trajectory_completion_rate": NAN,
            "first_failure_waypoint_mean": NAN,
            "first_failure_waypoint_median": NAN,
            "chains_with_failure": 0,
            "longest_failure_streak_max": NAN,
            "longest_failure_streak_mean": NAN,
            "failure_streak_mean_length": NAN,
            "num_failure_streaks": 0,
            "recovery_count": 0,
            "recovery_after_failure_rate": NAN,
        }

    first_failures: List[float] = []
    longest: List[float] = []
    streak_lengths: List[int] = []
    complete = 0
    recoveries = 0
    failure_then_next = 0

    for chain in chains.values():
        successes = [bool(row.get("success")) for row in chain]
        waypoints = [int(row["waypoint_index"]) for row in chain]
        if all(successes):
            complete += 1
        for index, ok in enumerate(successes):
            if not ok:
                first_failures.append(float(waypoints[index]))
                break
        current = 0
        chain_longest = 0
        for index, ok in enumerate(successes):
            if ok:
                if current:
                    streak_lengths.append(current)
                current = 0
            else:
                current += 1
                chain_longest = max(chain_longest, current)
            # recovery: this waypoint succeeded and the previous one failed
            if index > 0 and ok and not successes[index - 1]:
                recoveries += 1
            if index > 0 and not successes[index - 1]:
                failure_then_next += 1
        if current:
            streak_lengths.append(current)
        longest.append(float(chain_longest))

    return {
        "num_chains": len(chains),
        "trajectory_completion_rate": complete / len(chains),
        "trajectory_completion_count": complete,
        "first_failure_waypoint_mean": float(np.mean(first_failures)) if first_failures else NAN,
        "first_failure_waypoint_median": (
            float(np.median(first_failures)) if first_failures else NAN
        ),
        "chains_with_failure": len(first_failures),
        "longest_failure_streak_max": float(np.max(longest)) if longest else NAN,
        "longest_failure_streak_mean": float(np.mean(longest)) if longest else NAN,
        "failure_streak_mean_length": (
            float(np.mean(streak_lengths)) if streak_lengths else NAN
        ),
        "num_failure_streaks": len(streak_lengths),
        "recovery_count": recoveries,
        "recovery_after_failure_rate": (
            recoveries / failure_then_next if failure_then_next else NAN
        ),
    }


def method_summary(
    rows: Sequence[dict], config: EvaluationProtocolConfig
) -> List[dict]:
    """One summary row per ``(protocol, seed, method)``."""
    out: List[dict] = []
    keys = sorted({(row["protocol"], int(row["seed"]), row["method"]) for row in rows})
    for protocol, seed, method in keys:
        subset = [
            row
            for row in rows
            if row["protocol"] == protocol
            and int(row["seed"]) == seed
            and row["method"] == method
        ]
        entry: Dict[str, object] = {
            "protocol": protocol,
            "seed": seed,
            "method": method,
            "checkpoint": subset[0].get("checkpoint", ""),
            "num_waypoints": len(subset),
            "num_trials": len({row["trial_id"] for row in subset}),
            "num_trajectories": len({row["trajectory_id"] for row in subset}),
        }
        entry.update(success_block(subset))
        entry.update(accuracy_block(subset))
        entry.update(dls_block(subset))
        entry.update(policy_safety_block(subset))
        entry.update(continuity_block(subset))
        entry.update(failure_block(subset))
        # Warm-start-only accuracy, which is what the accuracy gate is judged on.
        warm = _partition_rows(subset, PARTITION_WARM_START)
        warm_accuracy = accuracy_block(warm)
        entry["warm_start_position_rmse_mm"] = warm_accuracy["position_rmse_mm"]
        entry["warm_start_orientation_rmse_deg"] = warm_accuracy["orientation_rmse_deg"]
        entry["warm_start_iterations_mean"] = dls_block(warm)["iterations_mean"]
        out.append(entry)
    return out


# ---------------------------------------------------------------------------------------
# grouped summaries
# ---------------------------------------------------------------------------------------


def grouped_summary(
    rows: Sequence[dict],
    config: EvaluationProtocolConfig,
    *,
    group_kinds: Sequence[str] = GROUP_KINDS,
) -> List[dict]:
    """Success/accuracy/cost per facet: difficulty, shape, orientation mode, anchor, trajectory."""
    out: List[dict] = []
    keys = sorted({(row["protocol"], int(row["seed"]), row["method"]) for row in rows})
    for protocol, seed, method in keys:
        subset = [
            row
            for row in rows
            if row["protocol"] == protocol
            and int(row["seed"]) == seed
            and row["method"] == method
        ]
        for kind in group_kinds:
            for value in sorted({str(row.get(kind, "")) for row in subset}):
                group_rows = [row for row in subset if str(row.get(kind, "")) == value]
                warm = _partition_rows(group_rows, PARTITION_WARM_START)
                accuracy = accuracy_block(group_rows)
                cost = dls_block(group_rows)
                out.append(
                    {
                        "protocol": protocol,
                        "seed": seed,
                        "method": method,
                        "group_kind": kind,
                        "group_value": value,
                        "num_waypoints": len(group_rows),
                        "num_trials": len({row["trial_id"] for row in group_rows}),
                        "warm_start_success_rate": _rate(warm, "success"),
                        "warm_start_count": len(warm),
                        "all_waypoint_success_rate": _rate(group_rows, "success"),
                        "waypoint_0_success_rate": _rate(
                            _partition_rows(group_rows, PARTITION_INITIALIZATION), "success"
                        ),
                        "position_rmse_mm": accuracy["position_rmse_mm"],
                        "position_p95_mm": accuracy["position_p95_mm"],
                        "orientation_rmse_deg": accuracy["orientation_rmse_deg"],
                        "orientation_p95_deg": accuracy["orientation_p95_deg"],
                        "iterations_mean": cost["iterations_mean"],
                        "iterations_p95": cost["iterations_p95"],
                        "safety_fallback_rate": _rate(group_rows, "safety_fallback_used"),
                        "action_norm_mean": _distribution(_floats(group_rows, "action_norm"))[
                            "mean"
                        ],
                    }
                )
    return out


def waypoint_depth_summary(
    rows: Sequence[dict], config: EvaluationProtocolConfig
) -> List[dict]:
    """Per-bin depth profile: does the policy hold up as the warm-start chain gets longer?"""
    out: List[dict] = []
    keys = sorted({(row["protocol"], int(row["seed"]), row["method"]) for row in rows})
    bin_names = [bucket.name for bucket in config.waypoint_bins]
    for protocol, seed, method in keys:
        subset = [
            row
            for row in rows
            if row["protocol"] == protocol
            and int(row["seed"]) == seed
            and row["method"] == method
        ]
        for name in bin_names:
            bucket_rows = [row for row in subset if row.get("waypoint_bin") == name]
            if not bucket_rows:
                continue
            accuracy = accuracy_block(bucket_rows)
            cost = dls_block(bucket_rows)
            warm = _partition_rows(bucket_rows, PARTITION_WARM_START)
            spec = next(item for item in config.waypoint_bins if item.name == name)
            out.append(
                {
                    "protocol": protocol,
                    "seed": seed,
                    "method": method,
                    "waypoint_bin": name,
                    "bin_start": spec.start,
                    "bin_end": spec.end,
                    "num_waypoints": len(bucket_rows),
                    "success_rate": _rate(bucket_rows, "success"),
                    "warm_start_success_rate": _rate(warm, "success"),
                    "position_rmse_mm": accuracy["position_rmse_mm"],
                    "orientation_rmse_deg": accuracy["orientation_rmse_deg"],
                    "iterations_mean": cost["iterations_mean"],
                    "stagnation_rate": cost["stagnation_rate"],
                    "safety_fallback_rate": _rate(bucket_rows, "safety_fallback_used"),
                    "continuity_violation_count": _count(bucket_rows, "continuity_violation"),
                    "action_norm_mean": _distribution(_floats(bucket_rows, "action_norm"))["mean"],
                }
            )
    return out


def trajectory_results(
    rows: Sequence[dict], config: EvaluationProtocolConfig
) -> List[dict]:
    """One row per evaluated chain -- the bootstrap's resampling unit."""
    out: List[dict] = []
    keys = sorted(
        {(row["protocol"], int(row["seed"]), row["method"], row["trial_id"]) for row in rows}
    )
    for protocol, seed, method, trial_id in keys:
        chain = sorted(
            (
                row
                for row in rows
                if row["protocol"] == protocol
                and int(row["seed"]) == seed
                and row["method"] == method
                and row["trial_id"] == trial_id
            ),
            key=lambda row: int(row["waypoint_index"]),
        )
        warm = _partition_rows(chain, PARTITION_WARM_START)
        accuracy = accuracy_block(chain)
        cost = dls_block(chain)
        failure = failure_block(chain)
        first = chain[0]
        out.append(
            {
                "protocol": protocol,
                "seed": seed,
                "method": method,
                "trial_id": trial_id,
                "trajectory_id": first["trajectory_id"],
                "trajectory_family": first["trajectory_family"],
                "shape": first["shape"],
                "anchor_class": first["anchor_class"],
                "orientation_mode": first["orientation_mode"],
                "difficulty": first["difficulty"],
                "num_waypoints": len(chain),
                "waypoint_0_success": bool(chain[0].get("success"))
                if chain[0].get("partition") == PARTITION_INITIALIZATION
                else None,
                "warm_start_success_count": _count(warm, "success"),
                "warm_start_count": len(warm),
                "warm_start_success_rate": _rate(warm, "success"),
                "all_waypoint_success_count": _count(chain, "success"),
                "all_waypoint_success_rate": _rate(chain, "success"),
                "trajectory_complete": bool(all(bool(row.get("success")) for row in chain)),
                "position_rmse_mm": accuracy["position_rmse_mm"],
                "position_max_mm": accuracy["position_max_mm"],
                "orientation_rmse_deg": accuracy["orientation_rmse_deg"],
                "orientation_max_deg": accuracy["orientation_max_deg"],
                "iterations_mean": cost["iterations_mean"],
                "iterations_total": float(np.sum(_floats(chain, "iterations"))),
                "runtime_s_total": cost["runtime_s_total"],
                "stagnation_count": cost["stagnation_count"],
                "max_iterations_count": cost["max_iterations_count"],
                "non_finite_count": cost["non_finite_count"],
                "first_failure_waypoint": failure["first_failure_waypoint_mean"],
                "longest_failure_streak": failure["longest_failure_streak_max"],
                "recovery_count": failure["recovery_count"],
                "safety_fallback_count": _count(chain, "safety_fallback_used"),
                "safety_violation_count": _count(chain, "safety_violation"),
                "continuity_violation_count": _count(chain, "continuity_violation"),
                "action_norm_mean": _distribution(_floats(chain, "action_norm"))["mean"],
            }
        )
    return out


# ---------------------------------------------------------------------------------------
# paired comparison
# ---------------------------------------------------------------------------------------


def _matched(
    rows: Sequence[dict], candidate: str, reference: str, protocol: str, seed: int
) -> Tuple[List[dict], List[dict]]:
    """Matched candidate/reference row pairs for one protocol and seed, in waypoint order."""

    def index(method: str) -> Dict[Tuple[str, int], dict]:
        return {
            (row["trial_id"], int(row["waypoint_index"])): row
            for row in rows
            if row["protocol"] == protocol
            and int(row["seed"]) == seed
            and row["method"] == method
        }

    left, right = index(candidate), index(reference)
    shared = sorted(set(left) & set(right))
    return [left[key] for key in shared], [right[key] for key in shared]


def paired_comparison(
    rows: Sequence[dict],
    config: EvaluationProtocolConfig,
    *,
    candidate: Optional[str] = None,
    reference: Optional[str] = None,
) -> List[dict]:
    """Candidate-vs-reference differences on matched waypoints, per protocol/seed/partition."""
    candidate = candidate or config.candidate_method
    reference = reference or config.reference_method
    out: List[dict] = []

    for protocol, seed in sorted(
        {(row["protocol"], int(row["seed"])) for row in rows}
    ):
        candidate_rows, reference_rows = _matched(rows, candidate, reference, protocol, seed)
        if not candidate_rows:
            continue
        for partition in (PARTITION_WARM_START, PARTITION_INITIALIZATION, PARTITION_ALL):
            pairs = [
                (left, right)
                for left, right in zip(candidate_rows, reference_rows)
                if partition == PARTITION_ALL or left.get("partition") == partition
            ]
            if not pairs:
                continue
            left_rows = [left for left, _ in pairs]
            right_rows = [right for _, right in pairs]

            candidate_success = _rate(left_rows, "success")
            reference_success = _rate(right_rows, "success")
            improvement_pp = (candidate_success - reference_success) * 100.0
            relative = (
                (candidate_success - reference_success) / reference_success
                if reference_success > 0
                else NAN
            )

            rescue = sum(
                1
                for left, right in pairs
                if bool(left.get("success")) and not bool(right.get("success"))
            )
            degradation = sum(
                1
                for left, right in pairs
                if not bool(left.get("success")) and bool(right.get("success"))
            )

            candidate_accuracy = accuracy_block(left_rows)
            reference_accuracy = accuracy_block(right_rows)
            candidate_cost = dls_block(left_rows)
            reference_cost = dls_block(right_rows)

            iteration_deltas = np.asarray(
                [
                    float(left["iterations"]) - float(right["iterations"])
                    for left, right in pairs
                ],
                dtype=np.float64,
            )
            runtime_ratio = (
                candidate_cost["runtime_s_mean"] / reference_cost["runtime_s_mean"]
                if reference_cost["runtime_s_mean"]
                and math.isfinite(reference_cost["runtime_s_mean"])
                and reference_cost["runtime_s_mean"] > 0
                else NAN
            )

            out.append(
                {
                    "protocol": protocol,
                    "seed": seed,
                    "candidate_method": candidate,
                    "reference_method": reference,
                    "partition": partition,
                    "num_matched_waypoints": len(pairs),
                    "num_matched_trials": len({left["trial_id"] for left in left_rows}),
                    "candidate_success_rate": candidate_success,
                    "reference_success_rate": reference_success,
                    "success_improvement_pp": improvement_pp,
                    "success_relative_improvement": relative,
                    "rescue_count": rescue,
                    "degradation_count": degradation,
                    "net_rescue": rescue - degradation,
                    "rescue_rate": rescue / len(pairs),
                    "degradation_rate": degradation / len(pairs),
                    "candidate_position_rmse_mm": candidate_accuracy["position_rmse_mm"],
                    "reference_position_rmse_mm": reference_accuracy["position_rmse_mm"],
                    "position_rmse_difference_mm": candidate_accuracy["position_rmse_mm"]
                    - reference_accuracy["position_rmse_mm"],
                    "candidate_orientation_rmse_deg": candidate_accuracy["orientation_rmse_deg"],
                    "reference_orientation_rmse_deg": reference_accuracy["orientation_rmse_deg"],
                    "orientation_rmse_difference_deg": candidate_accuracy["orientation_rmse_deg"]
                    - reference_accuracy["orientation_rmse_deg"],
                    "candidate_iterations_mean": candidate_cost["iterations_mean"],
                    "reference_iterations_mean": reference_cost["iterations_mean"],
                    "iteration_difference_mean": float(np.mean(iteration_deltas))
                    if iteration_deltas.size
                    else NAN,
                    "candidate_runtime_s_mean": candidate_cost["runtime_s_mean"],
                    "reference_runtime_s_mean": reference_cost["runtime_s_mean"],
                    "runtime_overhead_ratio": runtime_ratio,
                }
            )
    return out


def rescue_degradation(
    rows: Sequence[dict],
    config: EvaluationProtocolConfig,
    *,
    candidate: Optional[str] = None,
    reference: Optional[str] = None,
) -> List[dict]:
    """Rescue/degradation broken out by partition, difficulty and waypoint bin."""
    candidate = candidate or config.candidate_method
    reference = reference or config.reference_method
    out: List[dict] = []

    for protocol, seed in sorted({(row["protocol"], int(row["seed"])) for row in rows}):
        candidate_rows, reference_rows = _matched(rows, candidate, reference, protocol, seed)
        pairs = list(zip(candidate_rows, reference_rows))
        if not pairs:
            continue
        facets: List[Tuple[str, str, List[Tuple[dict, dict]]]] = [("overall", "all", pairs)]
        for kind in ("partition", "difficulty", "waypoint_bin", "orientation_mode", "shape"):
            for value in sorted({str(left.get(kind, "")) for left, _ in pairs}):
                facets.append(
                    (kind, value, [(l, r) for l, r in pairs if str(l.get(kind, "")) == value])
                )
        for kind, value, subset in facets:
            if not subset:
                continue
            rescue = sum(
                1 for left, right in subset if bool(left.get("success")) and not bool(right.get("success"))
            )
            degradation = sum(
                1 for left, right in subset if not bool(left.get("success")) and bool(right.get("success"))
            )
            both_ok = sum(
                1 for left, right in subset if bool(left.get("success")) and bool(right.get("success"))
            )
            both_fail = sum(
                1
                for left, right in subset
                if not bool(left.get("success")) and not bool(right.get("success"))
            )
            out.append(
                {
                    "protocol": protocol,
                    "seed": seed,
                    "candidate_method": candidate,
                    "reference_method": reference,
                    "group_kind": kind,
                    "group_value": value,
                    "num_matched_waypoints": len(subset),
                    "rescue_count": rescue,
                    "degradation_count": degradation,
                    "net_rescue": rescue - degradation,
                    "rescue_rate": rescue / len(subset),
                    "degradation_rate": degradation / len(subset),
                    "both_success_count": both_ok,
                    "both_failure_count": both_fail,
                    "discordant_count": rescue + degradation,
                }
            )
    return out


def failure_streaks(rows: Sequence[dict], config: EvaluationProtocolConfig) -> List[dict]:
    """Every individual failure streak, so the distribution can be inspected, not just its mean."""
    out: List[dict] = []
    for (protocol, trial_id), chain in sorted(_chain_rows(rows).items()):
        by_method: Dict[str, List[dict]] = collections.defaultdict(list)
        for row in chain:
            by_method[row["method"]].append(row)
        for method, method_rows in sorted(by_method.items()):
            method_rows.sort(key=lambda row: int(row["waypoint_index"]))
            streak_start: Optional[int] = None
            length = 0
            index = 0
            for row in method_rows:
                if not bool(row.get("success")):
                    if streak_start is None:
                        streak_start = int(row["waypoint_index"])
                    length += 1
                else:
                    if streak_start is not None:
                        index += 1
                        out.append(
                            {
                                "protocol": protocol,
                                "seed": int(method_rows[0]["seed"]),
                                "method": method,
                                "trial_id": trial_id,
                                "trajectory_id": method_rows[0]["trajectory_id"],
                                "difficulty": method_rows[0]["difficulty"],
                                "streak_index": index,
                                "start_waypoint": streak_start,
                                "end_waypoint": int(row["waypoint_index"]) - 1,
                                "length": length,
                                "recovered": True,
                            }
                        )
                    streak_start = None
                    length = 0
            if streak_start is not None:
                index += 1
                out.append(
                    {
                        "protocol": protocol,
                        "seed": int(method_rows[0]["seed"]),
                        "method": method,
                        "trial_id": trial_id,
                        "trajectory_id": method_rows[0]["trajectory_id"],
                        "difficulty": method_rows[0]["difficulty"],
                        "streak_index": index,
                        "start_waypoint": streak_start,
                        "end_waypoint": int(method_rows[-1]["waypoint_index"]),
                        "length": length,
                        "recovered": False,
                    }
                )
    return out


def continuity_metrics(rows: Sequence[dict], config: EvaluationProtocolConfig) -> List[dict]:
    """Continuity summary per protocol/seed/method, plus every individual violation."""
    out: List[dict] = []
    for protocol, seed, method in sorted(
        {(row["protocol"], int(row["seed"]), row["method"]) for row in rows}
    ):
        subset = [
            row
            for row in rows
            if row["protocol"] == protocol
            and int(row["seed"]) == seed
            and row["method"] == method
        ]
        block = continuity_block(subset)
        entry = {
            "protocol": protocol,
            "seed": seed,
            "method": method,
            "num_waypoints": len(subset),
            "max_joint_jump_limit_rad": config.max_joint_jump_rad,
            "max_delta_norm_limit_rad": config.max_delta_norm_rad,
        }
        entry.update(block)
        violations = [row for row in subset if bool(row.get("continuity_violation"))]
        entry["violation_waypoints"] = ";".join(
            f"{row['trial_id']}@{row['waypoint_index']}" for row in violations[:20]
        )
        out.append(entry)
    return out


def safety_summary(rows: Sequence[dict], config: EvaluationProtocolConfig) -> List[dict]:
    """Safety accept/reject/fallback counts, plus a per-reason breakdown."""
    out: List[dict] = []
    for protocol, seed, method in sorted(
        {(row["protocol"], int(row["seed"]), row["method"]) for row in rows}
    ):
        subset = [
            row
            for row in rows
            if row["protocol"] == protocol
            and int(row["seed"]) == seed
            and row["method"] == method
        ]
        reasons = collections.Counter(str(row.get("safety_reason") or "") for row in subset)
        rejections = sum(count for reason, count in reasons.items() if reason not in ("accepted", "not_applicable"))
        for reason, count in sorted(reasons.items()):
            reason_rows = [row for row in subset if str(row.get("safety_reason") or "") == reason]
            out.append(
                {
                    "protocol": protocol,
                    "seed": seed,
                    "method": method,
                    "safety_reason": reason,
                    "count": count,
                    "fraction_of_all_steps": count / max(1, len(subset)),
                    "fraction_of_rejections": (
                        count / rejections
                        if rejections and reason not in ("accepted", "not_applicable")
                        else 0.0
                    ),
                    "mean_action_norm": _distribution(_floats(reason_rows, "action_norm"))["mean"],
                    "mean_projection_distance_rad": _distribution(
                        _floats(reason_rows, "projection_distance_rad")
                    )["mean"],
                    "mean_seed_displacement_rad": _distribution(
                        _floats(reason_rows, "seed_displacement_rad")
                    )["mean"],
                    "safety_violation_count": _count(reason_rows, "safety_violation"),
                }
            )
    return out


def convergence_reason_counts(rows: Sequence[dict]) -> List[dict]:
    """Solver termination reasons per protocol/seed/method."""
    out: List[dict] = []
    for protocol, seed, method in sorted(
        {(row["protocol"], int(row["seed"]), row["method"]) for row in rows}
    ):
        subset = [
            row
            for row in rows
            if row["protocol"] == protocol
            and int(row["seed"]) == seed
            and row["method"] == method
        ]
        reasons = collections.Counter(str(row.get("convergence_reason") or "") for row in subset)
        for reason, count in sorted(reasons.items()):
            reason_rows = [
                row for row in subset if str(row.get("convergence_reason") or "") == reason
            ]
            out.append(
                {
                    "protocol": protocol,
                    "seed": seed,
                    "method": method,
                    "convergence_reason": reason,
                    "count": count,
                    "fraction": count / max(1, len(subset)),
                    "success_rate_within_reason": _rate(reason_rows, "success"),
                    "iterations_mean": _distribution(_floats(reason_rows, "iterations"))["mean"],
                    "position_rmse_mm": _distribution(
                        _floats(reason_rows, "position_error_m"), scale=1000.0
                    )["rmse"],
                }
            )
    return out
