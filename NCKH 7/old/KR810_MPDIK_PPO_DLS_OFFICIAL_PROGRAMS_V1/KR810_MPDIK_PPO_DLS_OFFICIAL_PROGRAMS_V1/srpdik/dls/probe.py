"""Stateless one-step micro-DLS probe (design sections 4.3, 10.2).

The probe is a *feature and safety* primitive, never an official IK solution:

- it runs exactly one ``dls_single_update`` (the locked math) from a given seed;
- it allocates its own MjData, so it cannot mutate any solver's simulation state;
- its output is never applied to the sequential state directly.

``ProbeResult.pose_score`` is the normalized score ``E(q)`` of design eq. 31:
``w_p * ||e_p|| / s_p + w_o * ||e_o|| / s_o`` with ``w_p + w_o = 1``. The scales come from
config, so the safety filter and the reward's error-improvement term use one shared normalizer.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from srpdik.dls.solver import dls_single_update
from srpdik.kinematics.forward_kinematics import forward_kinematics
from srpdik.kinematics.jacobian import geometric_jacobian_world
from srpdik.kinematics.joint_limit_utils import minimum_joint_limit_margin
from srpdik.kinematics.model_loader import ModelContext
from srpdik.kinematics.pose_error import (
    orientation_error_vector_world,
    position_error_vector,
)
from srpdik.kinematics.singularity_metrics import condition_number as safe_condition_number
from srpdik.kinematics.singularity_metrics import minimum_singular_value
from srpdik.exceptions import NumericalKinematicsError


@dataclass(frozen=True)
class ProbeResult:
    """Diagnostics from one micro-DLS probe step, plus the pre-step conditioning at the seed."""

    valid: bool
    failure_reason: Optional[str]
    q_seed: np.ndarray
    q_after: np.ndarray
    delta_q: np.ndarray
    #: Normalized pose score E(q) AFTER the single probe step (design eq. 31).
    pose_score: float
    position_error_m: float
    orientation_error_rad: float
    #: Conditioning and margin measured AT the seed, before the probe step.
    sigma_min: float
    condition_number: float
    minimum_margin: float


def normalized_pose_score(
    position_error_norm_m: float,
    orientation_error_norm_rad: float,
    position_scale_m: float,
    orientation_scale_rad: float,
    position_weight: float,
    orientation_weight: float,
) -> float:
    """Design eq. 31: ``w_p * ||e_p||/s_p + w_o * ||e_o||/s_o``.

    Returns ``inf`` for non-finite inputs so a degraded proposal can never score better than a
    valid one.
    """
    if not (np.isfinite(position_error_norm_m) and np.isfinite(orientation_error_norm_rad)):
        return float("inf")
    return float(
        position_weight * (position_error_norm_m / position_scale_m)
        + orientation_weight * (orientation_error_norm_rad / orientation_scale_rad)
    )


def _invalid(q_seed: np.ndarray, reason: str, nq: int) -> ProbeResult:
    return ProbeResult(
        valid=False,
        failure_reason=reason,
        q_seed=np.asarray(q_seed, dtype=np.float64).copy(),
        q_after=np.asarray(q_seed, dtype=np.float64).copy(),
        delta_q=np.zeros(nq, dtype=np.float64),
        pose_score=float("inf"),
        position_error_m=float("inf"),
        orientation_error_rad=float("inf"),
        sigma_min=0.0,
        condition_number=float("inf"),
        minimum_margin=float("-inf"),
    )


def micro_probe(
    model_context: ModelContext,
    q_seed: np.ndarray,
    target_position: np.ndarray,
    target_rotation: np.ndarray,
    dls_config: dict,
    score_config: dict,
) -> ProbeResult:
    """Run one locked-DLS update from ``q_seed`` and report normalized diagnostics.

    Never raises for anticipated numerical failure: an invalid seed, a non-finite FK/Jacobian, or
    a solver step failure all come back as ``valid=False`` with a ``failure_reason``.
    """
    nq = model_context.nq
    q_arr = np.asarray(q_seed, dtype=np.float64)
    if q_arr.shape != (nq,) or not np.all(np.isfinite(q_arr)):
        return _invalid(np.zeros(nq), "invalid_seed", nq)

    # Own MjData: a probe must never touch state a solver is using.
    data = model_context.new_data()

    try:
        J_seed = geometric_jacobian_world(model_context, q_arr, data=data)
    except NumericalKinematicsError:
        return _invalid(q_arr, "invalid_jacobian", nq)

    sigma_min = minimum_singular_value(J_seed)
    cond = safe_condition_number(J_seed)
    margin = minimum_joint_limit_margin(
        q_arr, model_context.operational_lower_rad, model_context.operational_upper_rad
    )

    step = dls_single_update(
        model_context, q_arr, target_position, target_rotation, dls_config, data=data
    )
    if step.failure_reason is not None or not np.all(np.isfinite(step.q_next)):
        return ProbeResult(
            valid=False,
            failure_reason=step.failure_reason or "non_finite_step",
            q_seed=q_arr.copy(),
            q_after=q_arr.copy(),
            delta_q=np.zeros(nq, dtype=np.float64),
            pose_score=float("inf"),
            position_error_m=float("inf"),
            orientation_error_rad=float("inf"),
            sigma_min=sigma_min,
            condition_number=cond,
            minimum_margin=margin,
        )

    pose_after = forward_kinematics(model_context, step.q_next, data=data)
    if not (
        np.all(np.isfinite(pose_after.position)) and np.all(np.isfinite(pose_after.rotation_matrix))
    ):
        return _invalid(q_arr, "invalid_fk", nq)

    e_p = position_error_vector(target_position, pose_after.position)
    e_o = orientation_error_vector_world(
        np.asarray(target_rotation, dtype=np.float64), pose_after.rotation_matrix
    )
    position_error_m = float(np.linalg.norm(e_p))
    orientation_error_rad = float(np.linalg.norm(e_o))

    score = normalized_pose_score(
        position_error_m,
        orientation_error_rad,
        float(score_config["position_scale_m"]),
        float(score_config["orientation_scale_rad"]),
        float(score_config["position_weight"]),
        float(score_config["orientation_weight"]),
    )

    return ProbeResult(
        valid=True,
        failure_reason=None,
        q_seed=q_arr.copy(),
        q_after=np.asarray(step.q_next, dtype=np.float64).copy(),
        delta_q=np.asarray(step.delta_q, dtype=np.float64).copy(),
        pose_score=score,
        position_error_m=position_error_m,
        orientation_error_rad=orientation_error_rad,
        sigma_min=sigma_min,
        condition_number=cond,
        minimum_margin=margin,
    )


def probe_direction(probe: ProbeResult, scale_rad: float) -> np.ndarray:
    """Observation feature (indices 29:36): the probe's joint direction, normalized and clipped.

    Returns zeros for an invalid probe so the observation stays finite while still distinguishing
    "the solver wants to move nowhere" from "the probe failed" (the latter is reported in info).
    """
    if not probe.valid or not np.all(np.isfinite(probe.delta_q)):
        return np.zeros_like(probe.delta_q, dtype=np.float64)
    return np.clip(probe.delta_q / scale_rad, -1.0, 1.0)
