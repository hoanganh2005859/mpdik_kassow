"""Paired, mode-dependent reward (design section 11, eq. 34-49).

Every term compares the hybrid solve against the pure-DLS baseline for the *same* task key --
never against an absolute standard. A hybrid result that is good in isolation but worse than
pure DLS on that task must score negative, because the research claim is "improve, or at
minimum do no harm to, the locked solver".

Two gates matter and are enforced structurally, not by convention:

- **Iteration improvement** is active only when baseline and hybrid both succeed (eq. 37).
  Otherwise a hybrid that stops early on stagnation would be paid for being fast at failing.
- **Smoothness** is active only when the hybrid achieves standard success *and* the required
  joint history exists (eq. 47). A robot that holds still while missing the pose gets nothing.
  In initialization mode the 2nd/3rd-difference terms are off entirely -- there is no valid
  history at a true trial start.

Non-finite handling: a NaN/Inf reward is never silently replaced by 0. Individual components
are computed from already-validated finite inputs; if the total still comes out non-finite, that
is a bug and ``compute_paired_reward`` raises RewardError with the offending breakdown.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from srpdik.constants import KNOWN_MODES, MODE_INITIALIZATION
from srpdik.dls.probe import normalized_pose_score
from srpdik.dls.solver import DLSResult
from srpdik.dls.success_tiers import classify_success
from srpdik.exceptions import RewardError, SRPDIKConfigError


@dataclass
class RewardBreakdown:
    """Per-component reward decomposition plus the diagnostic flags behind the gates."""

    total: float
    components: dict = field(default_factory=dict)
    flags: dict = field(default_factory=dict)

    def as_info(self) -> dict:
        return {"total": self.total, "components": dict(self.components), "flags": dict(self.flags)}


def _pose_score(result: DLSResult, scales: dict) -> float:
    """Normalized pose score E(q) for a completed solve (same normalizer as the safety probe)."""
    return normalized_pose_score(
        result.position_error_m,
        result.orientation_error_rad,
        float(scales["position_scale_m"]),
        float(scales["orientation_scale_rad"]),
        float(scales["position_weight"]),
        float(scales["orientation_weight"]),
    )


def _margin_penalty(margin: float, safe_margin: float) -> float:
    """Design eq. 42, evaluated on the worst-case joint margin at the seed."""
    if not np.isfinite(margin):
        return 1.0
    shortfall = max(0.0, (safe_margin - margin) / safe_margin)
    return float(shortfall ** 2)


def _sigma_penalty(sigma_min: float, safe_sigma: float) -> float:
    """Design eq. 43."""
    if not np.isfinite(sigma_min):
        return 1.0
    shortfall = max(0.0, (safe_sigma - sigma_min) / safe_sigma)
    return float(shortfall ** 2)


def _clip_unit(value: float) -> float:
    return float(np.clip(value, -1.0, 1.0))


def compute_paired_reward(
    baseline: DLSResult,
    hybrid: DLSResult,
    action: np.ndarray,
    safety_decision,
    mode: str,
    reward_config,
    *,
    success_tiers: dict,
    baseline_differences: Optional[dict] = None,
    hybrid_differences: Optional[dict] = None,
    history_success_ok: bool = True,
) -> RewardBreakdown:
    """Score one hybrid waypoint against its aligned pure-DLS baseline.

    Args:
        baseline: Pure warm-start DLS result for this exact task key.
        hybrid: The SR-PPO-DLS result for the same task and target.
        action: The raw actor output (penalized even when safety fell back).
        safety_decision: The ``SafetyDecision`` for this step.
        mode: ``initialization`` or ``tracking``.
        reward_config: Validated ``RewardConfig``.
        success_tiers: Locked coarse/standard/strict thresholds.
        baseline_differences/hybrid_differences: ``{"delta1","delta2","delta3"}`` joint
            differences, each ``None`` where the history does not support that order.
        history_success_ok: Whether the preceding waypoints needed by the smoothness gate also
            achieved standard success (design eq. 47).
    """
    if mode not in KNOWN_MODES:
        raise SRPDIKConfigError(f"unknown mode {mode!r}; expected one of {sorted(KNOWN_MODES)}")

    coefficients = reward_config.coefficients(mode)
    scales = reward_config.error_scales
    tier = reward_config.success_tier

    baseline_success = bool(classify_success(baseline, success_tiers)[tier])
    hybrid_success = bool(classify_success(hybrid, success_tiers)[tier])

    components = {}
    flags = {
        "mode": mode,
        "success_tier": tier,
        "baseline_success": baseline_success,
        "hybrid_success": hybrid_success,
        "rescue": (not baseline_success) and hybrid_success,
        "degradation": baseline_success and (not hybrid_success),
        "fallback_used": bool(safety_decision.fallback_used),
        "safety_reason": safety_decision.reason,
        "hybrid_finite": hybrid.is_finite(),
        "baseline_finite": baseline.is_finite(),
    }

    # ---- rescue / degradation (eq. 34-35) ------------------------------------------
    components["rescue"] = coefficients["c_rescue"] * float(flags["rescue"])
    components["degradation"] = -coefficients["c_degradation"] * float(flags["degradation"])

    # ---- pose error improvement (eq. 36) -------------------------------------------
    baseline_score = _pose_score(baseline, scales)
    hybrid_score = _pose_score(hybrid, scales)
    if np.isfinite(baseline_score) and np.isfinite(hybrid_score):
        error_improvement = _clip_unit(baseline_score - hybrid_score)
    elif np.isfinite(baseline_score) and not np.isfinite(hybrid_score):
        error_improvement = -1.0  # hybrid produced no usable pose: worst-case improvement
    elif not np.isfinite(baseline_score) and np.isfinite(hybrid_score):
        error_improvement = 1.0
    else:
        error_improvement = 0.0  # neither arm produced a usable pose: no evidence either way
    components["error_improvement"] = coefficients["c_error"] * error_improvement
    flags["baseline_pose_score"] = float(baseline_score)
    flags["hybrid_pose_score"] = float(hybrid_score)

    # ---- iteration improvement (eq. 37) -- gated on BOTH succeeding -----------------
    iteration_gate = baseline_success and hybrid_success
    flags["iteration_gate"] = iteration_gate
    if iteration_gate:
        delta_iterations = (baseline.iterations - hybrid.iterations) / reward_config.iteration_normalizer
        components["iteration_improvement"] = coefficients["c_iteration"] * _clip_unit(
            delta_iterations
        )
    else:
        components["iteration_improvement"] = 0.0

    # ---- action / limit / singularity / safety penalties (eq. 38-41) ----------------
    action_arr = np.asarray(action, dtype=np.float64)
    if np.all(np.isfinite(action_arr)):
        action_sq = float(np.dot(action_arr, action_arr))
    else:
        # A non-finite action is already rejected by safety; it still pays the maximum
        # penalty rather than escaping the term through a NaN.
        action_sq = float(action_arr.size)
        flags["non_finite_action"] = True
    components["action_penalty"] = -coefficients["c_action"] * action_sq

    margin_penalty = _margin_penalty(
        safety_decision.proposal_margin if safety_decision.accepted else safety_decision.base_margin,
        reward_config.margin_penalty["safe_margin"],
    )
    components["limit_penalty"] = -coefficients["c_margin"] * margin_penalty

    sigma_at_seed = (
        safety_decision.proposal_sigma_min
        if safety_decision.accepted
        else safety_decision.base_sigma_min
    )
    sigma_penalty = _sigma_penalty(sigma_at_seed, reward_config.margin_penalty["safe_sigma_min"])
    components["singularity_penalty"] = -coefficients["c_sigma"] * sigma_penalty

    components["fallback_penalty"] = -coefficients["c_fallback"] * float(
        safety_decision.fallback_used
    )

    # ---- smoothness (eq. 44-48) -- gated on hybrid standard success ----------------
    smoothness_gate = bool(hybrid_success and history_success_ok)
    flags["smoothness_gate"] = smoothness_gate
    smoothness_scales = reward_config.smoothness_scales
    order_coefficients = {
        "delta1": (coefficients["c_smooth_delta1"], smoothness_scales["delta1_scale_rad"]),
        "delta2": (coefficients["c_smooth_delta2"], smoothness_scales["delta2_scale_rad"]),
        "delta3": (coefficients["c_smooth_delta3"], smoothness_scales["delta3_scale_rad"]),
    }
    active_orders = []
    smoothness_total = 0.0
    if smoothness_gate and mode != MODE_INITIALIZATION:
        for order, (coefficient, scale) in order_coefficients.items():
            if coefficient == 0.0:
                continue
            base_diff = (baseline_differences or {}).get(order)
            hybrid_diff = (hybrid_differences or {}).get(order)
            if base_diff is None or hybrid_diff is None:
                continue
            base_magnitude = float(np.linalg.norm(base_diff))
            hybrid_magnitude = float(np.linalg.norm(hybrid_diff))
            if not (np.isfinite(base_magnitude) and np.isfinite(hybrid_magnitude)):
                continue
            smoothness_total += coefficient * _clip_unit(
                (base_magnitude - hybrid_magnitude) / scale
            )
            active_orders.append(order)
    components["smoothness"] = float(smoothness_total)
    flags["smoothness_orders_active"] = tuple(active_orders)

    total = float(sum(components.values()))
    if not np.isfinite(total):
        raise RewardError(
            "paired reward is non-finite; refusing to substitute 0. "
            f"components={components} flags={flags}"
        )

    return RewardBreakdown(total=total, components=components, flags=flags)
