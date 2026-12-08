"""Two-layer safety filter (design section 10).

Layer 1 -- hard feasibility. Reject on non-finite values, wrong dimension, an over-cap
projection displacement, an over-limit action/residual norm, a joint margin below the hard
floor, or a non-finite FK/Jacobian.

Layer 2 -- paired micro-DLS comparison. Run the *same* one-step locked probe from ``q_base``
and from ``q_projected``, then accept only if the proposal's normalized pose score is no worse
than the base's by more than ``tau(mode)``, and neither the joint margin nor ``sigma_min``
degrades past its tolerance.

On any rejection ``q_seed = q_base`` exactly (eq. 33), which makes the step numerically
identical to pure warm-start DLS. The environment still charges the raw-action penalty and a
small fallback penalty, so a policy cannot emit arbitrary actions, ride the fallback and collect
the baseline result for free (design section 10.3).

An asymmetry worth stating: a base that *already* sits below the hard margin floor does not
force the proposal to reach a feasible margin it cannot reach. The rule is relative in that
case -- the proposal must not make the margin worse -- which is exactly the design's
requirement in section 10.1.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from srpdik.constants import KNOWN_MODES, NUM_JOINTS
from srpdik.dls.probe import ProbeResult, micro_probe
from srpdik.exceptions import SRPDIKConfigError
from srpdik.kinematics.forward_kinematics import forward_kinematics
from srpdik.kinematics.jacobian import geometric_jacobian_world
from srpdik.kinematics.joint_limit_utils import minimum_joint_limit_margin
from srpdik.kinematics.model_loader import ModelContext
from srpdik.policy.action_projection import ResidualMapping


class SafetyReason:
    """The locked set of safety decision reasons."""

    ACCEPTED = "accepted"
    NON_FINITE_ACTION = "non_finite_action"
    NON_FINITE_CANDIDATE = "non_finite_candidate"
    EXCESSIVE_PROJECTION = "excessive_projection"
    EXCESSIVE_ACTION_NORM = "excessive_action_norm"
    EXCESSIVE_RESIDUAL_NORM = "excessive_residual_norm"
    JOINT_MARGIN = "joint_margin"
    INVALID_FK = "invalid_fk"
    INVALID_JACOBIAN = "invalid_jacobian"
    INVALID_PROBE = "invalid_probe"
    PROBE_DEGRADATION = "probe_degradation"
    MARGIN_DEGRADATION = "margin_degradation"
    SINGULARITY_DEGRADATION = "singularity_degradation"

    ALL = frozenset(
        {
            "accepted",
            "non_finite_action",
            "non_finite_candidate",
            "excessive_projection",
            "excessive_action_norm",
            "excessive_residual_norm",
            "joint_margin",
            "invalid_fk",
            "invalid_jacobian",
            "invalid_probe",
            "probe_degradation",
            "margin_degradation",
            "singularity_degradation",
        }
    )

    REJECTIONS = ALL - {"accepted"}


@dataclass(frozen=True)
class SafetyDecision:
    """Full record of one safety decision. Every field is populated on every path."""

    accepted: bool
    fallback_used: bool
    reason: str
    mode: str
    q_base: np.ndarray
    q_candidate: np.ndarray
    q_projected: np.ndarray
    q_seed: np.ndarray
    projection_distance: float
    action_norm: float
    residual_norm: float
    seed_displacement: float
    base_probe_score: float
    proposal_probe_score: float
    base_margin: float
    proposal_margin: float
    base_sigma_min: float
    proposal_sigma_min: float
    base_probe: Optional[ProbeResult] = None
    proposal_probe: Optional[ProbeResult] = None

    def as_info(self) -> dict:
        """JSON-friendly summary for the environment's ``info`` dict."""
        return {
            "accepted": self.accepted,
            "fallback_used": self.fallback_used,
            "reason": self.reason,
            "mode": self.mode,
            "projection_distance": self.projection_distance,
            "action_norm": self.action_norm,
            "residual_norm": self.residual_norm,
            "seed_displacement": self.seed_displacement,
            "base_probe_score": self.base_probe_score,
            "proposal_probe_score": self.proposal_probe_score,
            "base_margin": self.base_margin,
            "proposal_margin": self.proposal_margin,
            "base_sigma_min": self.base_sigma_min,
            "proposal_sigma_min": self.proposal_sigma_min,
        }


def _reject(
    mapping: ResidualMapping,
    reason: str,
    *,
    base_probe: Optional[ProbeResult] = None,
    proposal_probe: Optional[ProbeResult] = None,
    base_margin: float = float("nan"),
    proposal_margin: float = float("nan"),
) -> SafetyDecision:
    """Build a rejection whose seed is exactly ``q_base`` (bitwise, not a recomputation)."""
    q_base = np.asarray(mapping.q_base, dtype=np.float64)
    return SafetyDecision(
        accepted=False,
        fallback_used=True,
        reason=reason,
        mode=mapping.mode,
        q_base=q_base.copy(),
        q_candidate=np.asarray(mapping.q_candidate, dtype=np.float64).copy(),
        q_projected=np.asarray(mapping.q_projected, dtype=np.float64).copy(),
        q_seed=q_base.copy(),
        projection_distance=mapping.projection_distance,
        action_norm=mapping.action_norm,
        residual_norm=float(mapping.residual_norm) if mapping.finite else float("inf"),
        seed_displacement=0.0,
        base_probe_score=base_probe.pose_score if base_probe else float("nan"),
        proposal_probe_score=proposal_probe.pose_score if proposal_probe else float("nan"),
        base_margin=base_margin,
        proposal_margin=proposal_margin,
        base_sigma_min=base_probe.sigma_min if base_probe else float("nan"),
        proposal_sigma_min=proposal_probe.sigma_min if proposal_probe else float("nan"),
        base_probe=base_probe,
        proposal_probe=proposal_probe,
    )


def select_safe_seed(
    model_context: ModelContext,
    mapping: ResidualMapping,
    target_position: np.ndarray,
    target_rotation: np.ndarray,
    dls_config: dict,
    safety_config,
) -> SafetyDecision:
    """Decide whether to use the proposed seed, and return the full decision record.

    Args:
        mapping: The already-computed residual mapping (from ``map_action_to_seed``).
        target_position/target_rotation: This waypoint's target pose.
        dls_config: The verified locked DLS parameters -- the probe uses the locked math.
        safety_config: Validated ``SafetyConfig``.
    """
    mode = mapping.mode
    if mode not in KNOWN_MODES:
        raise SRPDIKConfigError(f"unknown mode {mode!r}")

    lower = model_context.operational_lower_rad
    upper = model_context.operational_upper_rad

    # ---- Layer 1: hard feasibility -------------------------------------------------
    if np.asarray(mapping.action).shape != (NUM_JOINTS,):
        return _reject(mapping, SafetyReason.NON_FINITE_ACTION)
    if not np.all(np.isfinite(mapping.action)):
        return _reject(mapping, SafetyReason.NON_FINITE_ACTION)
    if not mapping.finite:
        return _reject(mapping, SafetyReason.NON_FINITE_CANDIDATE)

    if mapping.action_norm > safety_config.max_action_norm:
        return _reject(mapping, SafetyReason.EXCESSIVE_ACTION_NORM)
    if mapping.residual_norm > safety_config.max_residual_norm_rad:
        return _reject(mapping, SafetyReason.EXCESSIVE_RESIDUAL_NORM)
    if mapping.projection_distance > safety_config.projection_cap_rad[mode]:
        return _reject(mapping, SafetyReason.EXCESSIVE_PROJECTION)

    base_margin = minimum_joint_limit_margin(mapping.q_base, lower, upper)
    proposal_margin = minimum_joint_limit_margin(mapping.q_projected, lower, upper)

    floor = safety_config.hard_margin_floor
    if proposal_margin < floor:
        # Relative rule when the base is already below the floor: the proposal may stay in an
        # infeasible-margin region it did not create, but must not make it worse.
        if base_margin >= floor or proposal_margin < base_margin:
            return _reject(
                mapping,
                SafetyReason.JOINT_MARGIN,
                base_margin=base_margin,
                proposal_margin=proposal_margin,
            )

    data = model_context.new_data()
    fk_proposal = forward_kinematics(model_context, mapping.q_projected, data=data)
    if not (
        np.all(np.isfinite(fk_proposal.position))
        and np.all(np.isfinite(fk_proposal.rotation_matrix))
    ):
        return _reject(
            mapping,
            SafetyReason.INVALID_FK,
            base_margin=base_margin,
            proposal_margin=proposal_margin,
        )
    try:
        geometric_jacobian_world(model_context, mapping.q_projected, data=data)
    except Exception:
        return _reject(
            mapping,
            SafetyReason.INVALID_JACOBIAN,
            base_margin=base_margin,
            proposal_margin=proposal_margin,
        )

    # ---- Layer 2: paired micro-DLS probe -------------------------------------------
    score_config = safety_config.pose_score
    base_probe = micro_probe(
        model_context, mapping.q_base, target_position, target_rotation, dls_config, score_config
    )
    proposal_probe = micro_probe(
        model_context,
        mapping.q_projected,
        target_position,
        target_rotation,
        dls_config,
        score_config,
    )

    if not base_probe.valid or not proposal_probe.valid:
        return _reject(
            mapping,
            SafetyReason.INVALID_PROBE,
            base_probe=base_probe,
            proposal_probe=proposal_probe,
            base_margin=base_margin,
            proposal_margin=proposal_margin,
        )

    tau = safety_config.tau[mode]
    if proposal_probe.pose_score > base_probe.pose_score + tau:
        return _reject(
            mapping,
            SafetyReason.PROBE_DEGRADATION,
            base_probe=base_probe,
            proposal_probe=proposal_probe,
            base_margin=base_margin,
            proposal_margin=proposal_margin,
        )

    if proposal_margin < base_margin - safety_config.margin_degradation_tolerance:
        return _reject(
            mapping,
            SafetyReason.MARGIN_DEGRADATION,
            base_probe=base_probe,
            proposal_probe=proposal_probe,
            base_margin=base_margin,
            proposal_margin=proposal_margin,
        )

    if (
        proposal_probe.sigma_min
        < base_probe.sigma_min - safety_config.sigma_min_degradation_tolerance
    ):
        return _reject(
            mapping,
            SafetyReason.SINGULARITY_DEGRADATION,
            base_probe=base_probe,
            proposal_probe=proposal_probe,
            base_margin=base_margin,
            proposal_margin=proposal_margin,
        )

    q_seed = np.asarray(mapping.q_projected, dtype=np.float64).copy()
    return SafetyDecision(
        accepted=True,
        fallback_used=False,
        reason=SafetyReason.ACCEPTED,
        mode=mode,
        q_base=np.asarray(mapping.q_base, dtype=np.float64).copy(),
        q_candidate=np.asarray(mapping.q_candidate, dtype=np.float64).copy(),
        q_projected=np.asarray(mapping.q_projected, dtype=np.float64).copy(),
        q_seed=q_seed,
        projection_distance=mapping.projection_distance,
        action_norm=mapping.action_norm,
        residual_norm=mapping.residual_norm,
        seed_displacement=float(np.linalg.norm(q_seed - mapping.q_base)),
        base_probe_score=base_probe.pose_score,
        proposal_probe_score=proposal_probe.pose_score,
        base_margin=base_margin,
        proposal_margin=proposal_margin,
        base_sigma_min=base_probe.sigma_min,
        proposal_sigma_min=proposal_probe.sigma_min,
        base_probe=base_probe,
        proposal_probe=proposal_probe,
    )
