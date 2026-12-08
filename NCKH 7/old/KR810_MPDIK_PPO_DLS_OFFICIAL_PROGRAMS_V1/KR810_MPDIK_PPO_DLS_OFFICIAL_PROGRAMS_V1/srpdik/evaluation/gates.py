"""Acceptance gates and the overall verdict.

Nine gates, each a single explicit predicate with the number that decided it recorded alongside, so
a failing gate never has to be reverse-engineered from a summary table. Two are *validity* gates
(zero-action identity, safety violations): if either fails, the run is not scored at all, because
the numbers would be measuring a broken evaluator rather than a policy.

The verdict is deliberately not "pass/fail". A pipeline that runs correctly and demonstrates no
gain is a different, useful finding from one that regresses, and both are different from one that
is simply inconclusive because too few chains were evaluated. The six outcomes:

``MODEL_INVALID``
    The zero-action identity broke, or unsafe seeds reached the solver. Nothing else is reported as
    a result.
``REGRESSION``
    The candidate is significantly *worse* than pure DLS -- the upper confidence bound on the
    success difference is below zero, or accuracy/cost degraded past the locked tolerance.
``PIPELINE_VALID_NO_GAIN``
    Everything ran and was measured correctly; the success difference is not distinguishable from
    zero. This is the expected verdict for an under-trained artifact and is **not** an error.
``SMALL_POSITIVE_GAIN``
    A statistically credible improvement that does not reach the locked target.
``TARGET_GAIN_REACHED``
    Every gate passed, including the absolute success floor and the target improvement.
``INCONCLUSIVE``
    Too few chains for the bootstrap to produce an interval, so no claim either way is supportable.
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from srpdik.evaluation.config import EvaluationProtocolConfig
from srpdik.evaluation.success import PARTITION_WARM_START

VERDICT_MODEL_INVALID = "MODEL_INVALID"
VERDICT_REGRESSION = "REGRESSION"
VERDICT_PIPELINE_VALID_NO_GAIN = "PIPELINE_VALID_NO_GAIN"
VERDICT_SMALL_POSITIVE_GAIN = "SMALL_POSITIVE_GAIN"
VERDICT_TARGET_GAIN_REACHED = "TARGET_GAIN_REACHED"
VERDICT_INCONCLUSIVE = "INCONCLUSIVE"

KNOWN_VERDICTS = (
    VERDICT_MODEL_INVALID,
    VERDICT_REGRESSION,
    VERDICT_PIPELINE_VALID_NO_GAIN,
    VERDICT_SMALL_POSITIVE_GAIN,
    VERDICT_TARGET_GAIN_REACHED,
    VERDICT_INCONCLUSIVE,
)

#: Returned instead of a verdict when the evaluator itself cannot be trusted.
STATUS_MODEL_OR_EVALUATOR_INVALID = "MODEL_OR_EVALUATOR_INVALID"

NAN = float("nan")


@dataclass
class GateResult:
    """One gate: whether it passed, the observed value, the threshold, and why it matters."""

    name: str
    passed: Optional[bool]
    observed: object
    threshold: object
    comparison: str
    is_validity_gate: bool = False
    note: str = ""

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "passed": self.passed,
            "observed": self.observed,
            "threshold": self.threshold,
            "comparison": self.comparison,
            "is_validity_gate": self.is_validity_gate,
            "note": self.note,
        }


def _finite(value) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _find_comparison(
    comparisons: Sequence[dict], protocol: str, seed: int, partition: str
) -> Optional[dict]:
    for entry in comparisons:
        if (
            entry.get("protocol") == protocol
            and int(entry.get("seed", -1)) == int(seed)
            and entry.get("partition") == partition
        ):
            return entry
    return None


def _find_summary(summaries: Sequence[dict], protocol: str, seed: int, method: str) -> Optional[dict]:
    for entry in summaries:
        if (
            entry.get("protocol") == protocol
            and int(entry.get("seed", -1)) == int(seed)
            and entry.get("method") == method
        ):
            return entry
    return None


def evaluate_gates(
    *,
    config: EvaluationProtocolConfig,
    protocol: str,
    seed: int,
    method_summaries: Sequence[dict],
    comparisons: Sequence[dict],
    bootstrap: dict,
    identity_report: dict,
    partition: str = PARTITION_WARM_START,
) -> dict:
    """Evaluate all nine gates for one (protocol, seed) and derive the verdict."""
    candidate = config.candidate_method
    reference = config.reference_method

    comparison = _find_comparison(comparisons, protocol, seed, partition)
    candidate_summary = _find_summary(method_summaries, protocol, seed, candidate)
    intervals = (
        bootstrap.get("results", {})
        .get(protocol, {})
        .get(str(seed), {})
        .get(partition, {})
        .get("intervals", {})
    )
    success_ci = intervals.get("success_difference_pp", {})

    gates: List[GateResult] = []

    # ---- validity gates ---------------------------------------------------------------
    identical = bool(identity_report.get("identical", False))
    gates.append(
        GateResult(
            name="zero_action_identity",
            passed=identical if config.require_zero_action_identity else None,
            observed={
                "identical": identical,
                "num_mismatches": identity_report.get("num_mismatches"),
                "num_compared_waypoints": identity_report.get("num_compared_waypoints"),
                "max_position_error_diff_m": identity_report.get("max_position_error_diff_m"),
                "max_iteration_diff": identity_report.get("max_iteration_diff"),
            },
            threshold={
                "position_m": config.zero_action_position_tolerance_m,
                "orientation_deg": config.zero_action_orientation_tolerance_deg,
                "iterations": config.zero_action_iteration_tolerance,
            },
            comparison="zero residual must reproduce pure warm-start DLS exactly",
            is_validity_gate=True,
            note=(
                ""
                if identical
                else "the zero residual did not reproduce pure DLS; the model, projection, "
                "safety filter or evaluator is wrong and the run is not scorable"
            ),
        )
    )

    safety_violations = (
        int(candidate_summary.get("safety_violation_count", 0)) if candidate_summary else None
    )
    gates.append(
        GateResult(
            name="safety_violations",
            passed=(
                safety_violations is not None
                and safety_violations <= config.max_safety_violations
            ),
            observed=safety_violations,
            threshold=config.max_safety_violations,
            comparison="<=",
            is_validity_gate=True,
            note="an unsafe seed reaching the solver without a fallback",
        )
    )

    # ---- scoring gates ----------------------------------------------------------------
    warm_success = (
        _finite(candidate_summary.get("warm_start_success_rate")) if candidate_summary else None
    )
    gates.append(
        GateResult(
            name="trained_warm_start_success",
            passed=(
                warm_success is not None
                and warm_success >= config.min_trained_warm_start_success_rate
            ),
            observed=warm_success,
            threshold=config.min_trained_warm_start_success_rate,
            comparison=">=",
        )
    )

    improvement = _finite(comparison.get("success_improvement_pp")) if comparison else None
    gates.append(
        GateResult(
            name="success_improvement",
            passed=(
                improvement is not None and improvement >= config.min_success_improvement_pp
            ),
            observed=improvement,
            threshold=config.min_success_improvement_pp,
            comparison=">= (percentage points)",
        )
    )

    rescue = int(comparison.get("rescue_count", 0)) if comparison else None
    degradation = int(comparison.get("degradation_count", 0)) if comparison else None
    gates.append(
        GateResult(
            name="rescue_exceeds_degradation",
            passed=(
                (rescue is not None and degradation is not None and rescue > degradation)
                if config.require_rescue_exceeds_degradation
                else None
            ),
            observed={"rescue": rescue, "degradation": degradation,
                      "net": (rescue - degradation) if None not in (rescue, degradation) else None},
            threshold="rescue > degradation",
            comparison=">",
        )
    )

    continuity_violations = (
        int(candidate_summary.get("continuity_violation_count", 0)) if candidate_summary else None
    )
    gates.append(
        GateResult(
            name="continuity_violations",
            passed=(
                continuity_violations is not None
                and continuity_violations <= config.max_continuity_violations
            ),
            observed=continuity_violations,
            threshold=config.max_continuity_violations,
            comparison="<=",
            note=(
                f"a per-waypoint joint jump above {config.max_joint_jump_rad:.4f} rad or a step "
                f"norm above {config.max_delta_norm_rad:.4f} rad"
            ),
        )
    )

    position_delta = (
        _finite(comparison.get("position_rmse_difference_mm")) if comparison else None
    )
    orientation_delta = (
        _finite(comparison.get("orientation_rmse_difference_deg")) if comparison else None
    )
    accuracy_ok = (
        position_delta is not None
        and orientation_delta is not None
        and position_delta <= config.accuracy_position_rmse_worse_tolerance_mm
        and orientation_delta <= config.accuracy_orientation_rmse_worse_tolerance_deg
    )
    gates.append(
        GateResult(
            name="accuracy_not_materially_worse",
            passed=accuracy_ok if config.require_accuracy_not_materially_worse else None,
            observed={
                "position_rmse_difference_mm": position_delta,
                "orientation_rmse_difference_deg": orientation_delta,
            },
            threshold={
                "position_rmse_worse_tolerance_mm": config.accuracy_position_rmse_worse_tolerance_mm,
                "orientation_rmse_worse_tolerance_deg": config.accuracy_orientation_rmse_worse_tolerance_deg,
            },
            comparison="<= (candidate minus reference; positive means worse)",
        )
    )

    iteration_delta = _finite(comparison.get("iteration_difference_mean")) if comparison else None
    runtime_ratio = _finite(comparison.get("runtime_overhead_ratio")) if comparison else None
    cost_ok = (
        iteration_delta is not None
        and iteration_delta <= config.cost_iteration_overhead_tolerance
        and (
            runtime_ratio is None
            or runtime_ratio <= config.cost_runtime_overhead_ratio_tolerance
        )
    )
    gates.append(
        GateResult(
            name="cost_within_tolerance",
            passed=cost_ok if config.require_cost_within_tolerance else None,
            observed={
                "iteration_difference_mean": iteration_delta,
                "runtime_overhead_ratio": runtime_ratio,
            },
            threshold={
                "iteration_overhead_tolerance": config.cost_iteration_overhead_tolerance,
                "runtime_overhead_ratio_tolerance": config.cost_runtime_overhead_ratio_tolerance,
            },
            comparison="<=",
        )
    )

    ci_lower = _finite(success_ci.get("ci_lower"))
    ci_upper = _finite(success_ci.get("ci_upper"))
    gates.append(
        GateResult(
            name="ci_lower_bound_above_zero",
            passed=(
                (ci_lower is not None and ci_lower > 0.0)
                if config.require_ci_lower_bound_above_zero
                else None
            ),
            observed={
                "ci_lower": ci_lower,
                "ci_upper": ci_upper,
                "confidence_level": success_ci.get("confidence_level"),
                "num_units": success_ci.get("num_units"),
                "note": success_ci.get("note", ""),
            },
            threshold=0.0,
            comparison="> (lower bound of the paired chain-level bootstrap CI)",
        )
    )

    # ---- verdict -----------------------------------------------------------------------
    validity_failed = [
        gate for gate in gates if gate.is_validity_gate and gate.passed is False
    ]
    scoring = [gate for gate in gates if not gate.is_validity_gate]
    passed_all = all(gate.passed for gate in scoring if gate.passed is not None)

    if validity_failed:
        verdict = VERDICT_MODEL_INVALID
        rationale = (
            "validity gate(s) failed: "
            + ", ".join(gate.name for gate in validity_failed)
            + ". The run is not scored."
        )
    elif ci_lower is None or ci_upper is None:
        verdict = VERDICT_INCONCLUSIVE
        rationale = (
            f"the paired chain-level bootstrap produced no interval "
            f"({success_ci.get('note') or 'insufficient matched chains'}), so neither a gain nor "
            f"a regression is supportable."
        )
    elif ci_upper < 0.0 or (
        config.require_accuracy_not_materially_worse and not accuracy_ok and improvement is not None and improvement <= 0.0
    ) or (
        config.require_cost_within_tolerance and not cost_ok and improvement is not None and improvement <= 0.0
    ):
        verdict = VERDICT_REGRESSION
        parts = []
        if ci_upper < 0.0:
            parts.append(
                f"the 95% CI upper bound on the success difference is {ci_upper:+.4f} pp, "
                f"entirely below zero"
            )
        if not accuracy_ok:
            parts.append("accuracy degraded past the locked tolerance")
        if not cost_ok:
            parts.append("solver cost degraded past the locked tolerance")
        rationale = "; ".join(parts) + "."
    elif passed_all:
        verdict = VERDICT_TARGET_GAIN_REACHED
        rationale = (
            f"every gate passed: warm-start success {warm_success:.4f} >= "
            f"{config.min_trained_warm_start_success_rate}, improvement {improvement:+.2f} pp >= "
            f"{config.min_success_improvement_pp} pp, and the CI lower bound "
            f"{ci_lower:+.4f} pp > 0."
        )
    elif ci_lower > 0.0:
        verdict = VERDICT_SMALL_POSITIVE_GAIN
        failed = [gate.name for gate in scoring if gate.passed is False]
        rationale = (
            f"the improvement is statistically credible (CI lower bound {ci_lower:+.4f} pp > 0) "
            f"but does not clear every locked gate; unmet: {failed}."
        )
    else:
        verdict = VERDICT_PIPELINE_VALID_NO_GAIN
        rationale = (
            f"the pipeline ran and was measured correctly, but the success difference "
            f"({improvement:+.4f} pp if measured) is not distinguishable from zero "
            f"(95% CI [{ci_lower:+.4f}, {ci_upper:+.4f}] pp includes zero). This is a valid "
            f"outcome, not an error."
        )

    return {
        "protocol": protocol,
        "seed": seed,
        "partition": partition,
        "candidate_method": candidate,
        "reference_method": reference,
        "verdict": verdict,
        "rationale": rationale,
        "all_scoring_gates_passed": bool(passed_all),
        "validity_gates_passed": not validity_failed,
        "gates": [gate.as_dict() for gate in gates],
        "historical_reference_note": (
            "The historical pure-DLS figures in the locked config are reference only; every "
            "difference reported here is against the pure_dls arm recomputed on these same "
            "paired samples."
        ),
    }


def aggregate_verdict(gate_results: Sequence[dict]) -> str:
    """Combine per-(protocol, seed) verdicts into one overall verdict.

    Severity order, worst first: any invalid model invalidates everything; a regression anywhere
    outranks a gain elsewhere; ``TARGET_GAIN_REACHED`` requires every scored unit to reach it.
    """
    if not gate_results:
        return VERDICT_INCONCLUSIVE
    verdicts = [entry.get("verdict") for entry in gate_results]
    for severe in (VERDICT_MODEL_INVALID, VERDICT_REGRESSION):
        if severe in verdicts:
            return severe
    if all(verdict == VERDICT_TARGET_GAIN_REACHED for verdict in verdicts):
        return VERDICT_TARGET_GAIN_REACHED
    if any(verdict == VERDICT_TARGET_GAIN_REACHED for verdict in verdicts) or any(
        verdict == VERDICT_SMALL_POSITIVE_GAIN for verdict in verdicts
    ):
        return VERDICT_SMALL_POSITIVE_GAIN
    if all(verdict == VERDICT_INCONCLUSIVE for verdict in verdicts):
        return VERDICT_INCONCLUSIVE
    return VERDICT_PIPELINE_VALID_NO_GAIN


def gate_results_payload(
    entries: Sequence[dict],
    *,
    config: EvaluationProtocolConfig,
    identity_report: dict,
    status: Optional[str] = None,
) -> dict:
    """The full ``gate_results.json`` payload."""
    overall = status or (
        STATUS_MODEL_OR_EVALUATOR_INVALID
        if not identity_report.get("identical", False)
        else aggregate_verdict(entries)
    )
    return {
        "schema_version": "evaluation-gates-v1.0.0",
        "protocol_config_hash": config.config_hash,
        "protocol_config_source": config.source_path,
        "candidate_method": config.candidate_method,
        "reference_method": config.reference_method,
        "headline_partition": config.headline_partition,
        "overall_verdict": overall,
        "known_verdicts": list(KNOWN_VERDICTS),
        "zero_action_identity": identity_report,
        "per_unit": list(entries),
        "gate_thresholds": {
            "min_trained_warm_start_success_rate": config.min_trained_warm_start_success_rate,
            "min_success_improvement_pp": config.min_success_improvement_pp,
            "require_rescue_exceeds_degradation": config.require_rescue_exceeds_degradation,
            "require_zero_action_identity": config.require_zero_action_identity,
            "max_safety_violations": config.max_safety_violations,
            "max_continuity_violations": config.max_continuity_violations,
            "require_accuracy_not_materially_worse": config.require_accuracy_not_materially_worse,
            "require_cost_within_tolerance": config.require_cost_within_tolerance,
            "require_ci_lower_bound_above_zero": config.require_ci_lower_bound_above_zero,
        },
    }
