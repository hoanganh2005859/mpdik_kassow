"""Locked Damped Least Squares IK solver -- ported math-identical from mpdik_kassow.

Solves, per update, the weighted-damped normal equations equivalent to

    minimize ||W^(1/2) (J @ delta_q - e)||^2 + lambda^2 ||delta_q||^2

via ``(J.T @ W @ J + lambda^2 * I) @ delta_q = J.T @ W @ e`` using ``np.linalg.solve`` (never a
direct ``np.linalg.inv``). Damping lambda is adaptive in sigma_min. An optional null-space
joint-centering term uses the Moore-Penrose pseudo-inverse projector ``(I - J^+ J)``; under the
locked ``cand_D_pure_dls`` config ``joint_limit_avoidance`` is false, so only the exact weighted
DLS term is used.

DO NOT MODIFY the math, the termination rules, the stagnation window, or the failure reasons.
The paired baseline-vs-hybrid comparison is only valid if the solver is bit-for-bit the same in
both arms and differs solely in the seed it is handed. ``tests/test_dls_regression.py`` pins
this behavior against values recorded from the source implementation.

V5 addition (spec section 5): ``solve_dls_until_converged`` also tracks the best *internal*
iterate seen during the solve, ranked by the combined normalized error (spec section 10), and
returns it as ``DLSResult.q_best_iterate`` alongside the usual final ``q_solution``. This is a
pure additive extension -- the update formula, the termination rules, and every existing
``DLSResult``/``DLSStepResult`` field are unchanged from V1-V5. Only an online running-best
record is kept (never the full per-iteration joint-vector history), so this adds O(1) memory.
"""

import time
from dataclasses import dataclass, field
from typing import Optional

import mujoco
import numpy as np

from srpdik.kinematics.adaptive_damping import compute_adaptive_damping
from srpdik.kinematics.forward_kinematics import forward_kinematics
from srpdik.kinematics.jacobian import geometric_jacobian_world
from srpdik.kinematics.joint_limit_utils import (
    clip_to_operational_limits,
    joint_centering_gradient,
    minimum_joint_limit_margin,
    operational_limit_violation_mask,
)
from srpdik.kinematics.model_loader import ModelContext
from srpdik.kinematics.pose_error import full_pose_error, weighted_pose_error
from srpdik.kinematics.rotation_utils import validate_rotation_matrix
from srpdik.kinematics.singularity_metrics import condition_number as safe_condition_number
from srpdik.kinematics.singularity_metrics import minimum_singular_value
from srpdik.exceptions import NumericalKinematicsError

# Deferred import (function-local, see solve_dls_until_converged): srpdik.mpdik_constants imports
# srpdik.dls.locked_config, and srpdik.dls's package __init__ eagerly imports this module, so a
# module-level import of srpdik.mpdik_error_metrics (which itself imports srpdik.mpdik_constants)
# here would be circular. By the time solve_dls_until_converged is actually called,
# srpdik.mpdik_constants has always finished initializing.

#: Locked stagnation rule (mirrors the source solver's module-level constants).
_STAGNATION_WINDOW = 5
_STAGNATION_MIN_RELATIVE_IMPROVEMENT = 1e-3


class DLSFailureReason:
    """The locked set of solver failure reasons. Values are the exact source strings."""

    NON_FINITE_JACOBIAN = "non_finite_jacobian"
    NON_FINITE_INPUT = "non_finite_input"
    LINEAR_SOLVE_FAILURE = "linear_solve_failure"
    JOINT_LIMIT_FAILURE = "joint_limit_failure"
    STAGNATION = "stagnation"
    MAX_ITERATIONS = "max_iterations"
    INVALID_TARGET = "invalid_target"

    ALL = frozenset(
        {
            "non_finite_jacobian",
            "non_finite_input",
            "linear_solve_failure",
            "joint_limit_failure",
            "stagnation",
            "max_iterations",
            "invalid_target",
        }
    )

    #: Reasons that are ordinary solver outcomes: the episode continues and propagation /
    #: recovery is measured. Nothing here justifies truncating an environment episode.
    ORDINARY = frozenset({"stagnation", "max_iterations", "joint_limit_failure"})


@dataclass
class DLSStepResult:
    """Result of a single ``dls_single_update`` call."""

    q_next: np.ndarray
    delta_q: np.ndarray
    sigma_min: float
    condition_number: float
    damping: float
    joint_limit_violation_before_clip: bool
    joint_limit_violation_after_clip: bool
    failure_reason: Optional[str]


@dataclass
class DLSResult:
    """Result of a full ``solve_dls_until_converged`` run.

    ``success`` is the solver's own termination criterion, which under the locked V2 config is
    the single "standard" success definition (0.0001 m / 0.1 deg) -- see
    ``srpdik.dls.standard_success`` and ``configs/standard.json``.

    V5 additions (spec section 5): ``q_best_iterate`` and the ``best_*`` fields track the best
    internal iterate of *this* solve (by combined normalized error, spec section 10), which is
    ``q_solution`` itself when the solve succeeds, but may be an earlier, closer iterate than the
    final ``q_solution`` when the solve fails (stagnation/max_iterations can drift slightly away
    from the closest point reached). A failed solve's failure *candidate* for V5's rescue ranking
    is always ``q_best_iterate``, never the raw final ``q_solution``.
    """

    q_solution: np.ndarray
    success: bool
    iterations: int
    position_error_m: float
    orientation_error_rad: float
    orientation_error_deg: float
    solve_time_ms: float
    sigma_min: float
    condition_number: float
    damping: float
    joint_limit_violation: bool
    minimum_joint_limit_margin: float
    failure_reason: Optional[str]
    error_history: Optional[list] = field(default=None)

    #: V5 best-internal-iterate tracking (spec section 5). Populated on every return path.
    q_best_iterate: np.ndarray = field(default=None)
    best_iterate_index: int = 0
    best_position_error_m: float = float("inf")
    best_orientation_error_rad: float = float("inf")
    best_orientation_error_deg: float = float("inf")
    best_combined_normalized_error: float = 1.0

    def is_finite(self) -> bool:
        """True when the returned joint solution contains no NaN/Inf.

        A solver *failure* (stagnation, max_iterations) still returns a finite partial
        solution; only a non-finite solution is a fatal numerical condition.
        """
        return bool(np.all(np.isfinite(self.q_solution)))

    def is_best_iterate_finite(self) -> bool:
        """True when the tracked best internal iterate contains no NaN/Inf."""
        return bool(np.all(np.isfinite(self.q_best_iterate)))


def _pose_error_components(target_position, target_rotation, current_position, current_rotation):
    e = full_pose_error(target_position, target_rotation, current_position, current_rotation)
    position_error_m = float(np.linalg.norm(e[:3]))
    orientation_error_rad = float(np.linalg.norm(e[3:]))
    return e, position_error_m, orientation_error_rad


def dls_single_update(
    model_context: ModelContext,
    q: np.ndarray,
    target_position: np.ndarray,
    target_rotation: np.ndarray,
    config: dict,
    data: Optional[mujoco.MjData] = None,
) -> DLSStepResult:
    """Perform one weighted, adaptively-damped DLS update step from ``q`` toward the target.

    Assumes ``q``, ``target_position`` and ``target_rotation`` have already been validated by the
    caller. Never raises for anticipated numerical failure modes; instead returns a
    DLSStepResult with ``failure_reason`` set and ``q_next`` left equal to the input ``q``.

    This is also the micro-probe primitive used by the safety filter and the observation
    builder. It never mutates ``model_context`` and only writes into the caller-supplied (or a
    freshly allocated) MjData, so a probe cannot perturb solver state.
    """
    nq = model_context.nq
    working_data = data if data is not None else model_context.new_data()
    lower = model_context.operational_lower_rad
    upper = model_context.operational_upper_rad

    try:
        J = geometric_jacobian_world(model_context, q, data=working_data)
    except NumericalKinematicsError:
        return DLSStepResult(
            q_next=np.asarray(q, dtype=np.float64).copy(),
            delta_q=np.zeros(nq),
            sigma_min=0.0,
            condition_number=float("inf"),
            damping=0.0,
            joint_limit_violation_before_clip=bool(
                np.any(operational_limit_violation_mask(q, lower, upper))
            ),
            joint_limit_violation_after_clip=bool(
                np.any(operational_limit_violation_mask(q, lower, upper))
            ),
            failure_reason=DLSFailureReason.NON_FINITE_JACOBIAN,
        )

    current_pose = forward_kinematics(model_context, q, data=working_data)
    if not (
        np.all(np.isfinite(current_pose.position))
        and np.all(np.isfinite(current_pose.rotation_matrix))
    ):
        return DLSStepResult(
            q_next=np.asarray(q, dtype=np.float64).copy(),
            delta_q=np.zeros(nq),
            sigma_min=0.0,
            condition_number=float("inf"),
            damping=0.0,
            joint_limit_violation_before_clip=bool(
                np.any(operational_limit_violation_mask(q, lower, upper))
            ),
            joint_limit_violation_after_clip=bool(
                np.any(operational_limit_violation_mask(q, lower, upper))
            ),
            failure_reason=DLSFailureReason.NON_FINITE_INPUT,
        )

    e, _, _ = _pose_error_components(
        target_position, target_rotation, current_pose.position, current_pose.rotation_matrix
    )

    sigma_min = minimum_singular_value(J)
    cond = safe_condition_number(J)

    if config.get("damping_mode", "adaptive") == "adaptive":
        damping = compute_adaptive_damping(
            sigma_min,
            config["singularity_sigma_threshold"],
            config["lambda_min"],
            config["lambda_max"],
        )
    else:
        damping = float(config.get("lambda_default", config["lambda_min"]))

    position_weight = float(config.get("position_weight", 1.0))
    orientation_weight = float(config.get("orientation_weight", 1.0))
    W = np.diag(np.array([position_weight] * 3 + [orientation_weight] * 3, dtype=np.float64))

    A = J.T @ W @ J + (damping ** 2) * np.eye(nq)
    b = J.T @ W @ e

    try:
        delta_q = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return DLSStepResult(
            q_next=np.asarray(q, dtype=np.float64).copy(),
            delta_q=np.zeros(nq),
            sigma_min=sigma_min,
            condition_number=cond,
            damping=damping,
            joint_limit_violation_before_clip=bool(
                np.any(operational_limit_violation_mask(q, lower, upper))
            ),
            joint_limit_violation_after_clip=bool(
                np.any(operational_limit_violation_mask(q, lower, upper))
            ),
            failure_reason=DLSFailureReason.LINEAR_SOLVE_FAILURE,
        )

    if config.get("joint_limit_avoidance", False):
        null_space_gain = float(config.get("null_space_gain", 0.0))
        if null_space_gain != 0.0:
            J_pinv = np.linalg.pinv(J)
            null_projector = np.eye(nq) - J_pinv @ J
            z = joint_centering_gradient(q, lower, upper)
            delta_q = delta_q + null_space_gain * (null_projector @ z)

    step_scale = float(config.get("step_scale", 1.0))
    delta_q = delta_q * step_scale

    max_joint_step = config.get("max_joint_step_rad")
    if max_joint_step is not None:
        delta_q = np.clip(delta_q, -float(max_joint_step), float(max_joint_step))

    q_candidate = q + delta_q

    if not np.all(np.isfinite(q_candidate)):
        return DLSStepResult(
            q_next=np.asarray(q, dtype=np.float64).copy(),
            delta_q=np.zeros(nq),
            sigma_min=sigma_min,
            condition_number=cond,
            damping=damping,
            joint_limit_violation_before_clip=bool(
                np.any(operational_limit_violation_mask(q, lower, upper))
            ),
            joint_limit_violation_after_clip=bool(
                np.any(operational_limit_violation_mask(q, lower, upper))
            ),
            failure_reason=DLSFailureReason.NON_FINITE_INPUT,
        )

    violation_before_clip = bool(np.any(operational_limit_violation_mask(q_candidate, lower, upper)))
    clip_enabled = bool(config.get("clip_to_operational_limits", False))

    if violation_before_clip and not clip_enabled:
        return DLSStepResult(
            q_next=np.asarray(q, dtype=np.float64).copy(),
            delta_q=np.zeros(nq),
            sigma_min=sigma_min,
            condition_number=cond,
            damping=damping,
            joint_limit_violation_before_clip=True,
            joint_limit_violation_after_clip=True,
            failure_reason=DLSFailureReason.JOINT_LIMIT_FAILURE,
        )

    q_final = clip_to_operational_limits(q_candidate, lower, upper) if clip_enabled else q_candidate
    violation_after_clip = bool(np.any(operational_limit_violation_mask(q_final, lower, upper)))

    return DLSStepResult(
        q_next=q_final,
        delta_q=delta_q,
        sigma_min=sigma_min,
        condition_number=cond,
        damping=damping,
        joint_limit_violation_before_clip=violation_before_clip,
        joint_limit_violation_after_clip=violation_after_clip,
        failure_reason=None,
    )


def solve_dls_until_converged(
    model_context: ModelContext,
    q_init: np.ndarray,
    target_position: np.ndarray,
    target_rotation: np.ndarray,
    config: dict,
    record_history: bool = False,
) -> DLSResult:
    """Iteratively solve IK for the target starting from ``q_init``.

    Checks the success condition at the initial state before performing any update (target ==
    current returns ``success=True, iterations=0`` with ``q_solution`` unchanged).

    ``config`` is required and must be the verified locked config
    (``srpdik.dls.load_locked_dls_config()``); there is deliberately no implicit default, so a
    caller can never silently solve under unlocked parameters.
    """
    from srpdik.mpdik_error_metrics import combined_normalized_error

    start_time = time.perf_counter()
    cfg = config

    q = model_context.validate_q(q_init).copy()
    lower = model_context.operational_lower_rad
    upper = model_context.operational_upper_rad

    target_position_arr = np.asarray(target_position, dtype=np.float64)
    target_rotation_arr = np.asarray(target_rotation, dtype=np.float64)

    target_valid = (
        target_position_arr.shape == (3,)
        and np.all(np.isfinite(target_position_arr))
        and target_rotation_arr.shape == (3, 3)
        and np.all(np.isfinite(target_rotation_arr))
        and validate_rotation_matrix(target_rotation_arr)
    )
    if not target_valid:
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return DLSResult(
            q_solution=q.copy(),
            success=False,
            iterations=0,
            position_error_m=float("inf"),
            orientation_error_rad=float("inf"),
            orientation_error_deg=float("inf"),
            solve_time_ms=elapsed_ms,
            sigma_min=0.0,
            condition_number=float("inf"),
            damping=0.0,
            joint_limit_violation=bool(np.any(operational_limit_violation_mask(q, lower, upper))),
            minimum_joint_limit_margin=minimum_joint_limit_margin(q, lower, upper),
            failure_reason=DLSFailureReason.INVALID_TARGET,
            error_history=[] if record_history else None,
            q_best_iterate=q.copy(),
            best_iterate_index=0,
            best_position_error_m=float("inf"),
            best_orientation_error_rad=float("inf"),
            best_orientation_error_deg=float("inf"),
            best_combined_normalized_error=combined_normalized_error(float("inf"), float("inf")),
        )

    max_iterations = int(cfg.get("max_iterations", 100))
    position_threshold_m = float(cfg["position_success_threshold_m"])
    orientation_threshold_deg = float(cfg["orientation_success_threshold_deg"])

    data = model_context.new_data()

    current_pose = forward_kinematics(model_context, q, data=data)
    e0, pos_err, orient_err_rad = _pose_error_components(
        target_position_arr, target_rotation_arr, current_pose.position, current_pose.rotation_matrix
    )
    orient_err_deg = float(np.degrees(orient_err_rad))
    position_weight = cfg.get("position_weight", 1.0)
    orientation_weight = cfg.get("orientation_weight", 1.0)
    combined_history = [
        float(np.linalg.norm(weighted_pose_error(e0, position_weight, orientation_weight)))
    ]
    history = list(combined_history) if record_history else None

    # V5 best-internal-iterate tracking (spec section 5): initialized from the pre-loop state so
    # a solve that never improves still reports a well-defined best iterate (itself).
    best_q = q.copy()
    best_index = 0
    best_pos_err = pos_err
    best_orient_err_rad = orient_err_rad
    best_orient_err_deg = orient_err_deg
    best_error = combined_normalized_error(pos_err, orient_err_deg)

    if pos_err <= position_threshold_m and orient_err_deg <= orientation_threshold_deg:
        J0 = geometric_jacobian_world(model_context, q, data=data)
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return DLSResult(
            q_solution=q.copy(),
            success=True,
            iterations=0,
            position_error_m=pos_err,
            orientation_error_rad=orient_err_rad,
            orientation_error_deg=orient_err_deg,
            solve_time_ms=elapsed_ms,
            sigma_min=minimum_singular_value(J0),
            condition_number=safe_condition_number(J0),
            damping=0.0,
            joint_limit_violation=bool(np.any(operational_limit_violation_mask(q, lower, upper))),
            minimum_joint_limit_margin=minimum_joint_limit_margin(q, lower, upper),
            failure_reason=None,
            error_history=history,
            q_best_iterate=best_q,
            best_iterate_index=best_index,
            best_position_error_m=best_pos_err,
            best_orientation_error_rad=best_orient_err_rad,
            best_orientation_error_deg=best_orient_err_deg,
            best_combined_normalized_error=best_error,
        )

    success = False
    failure_reason = None
    last_sigma_min = 0.0
    last_condition_number = float("inf")
    last_damping = 0.0
    last_violation = bool(np.any(operational_limit_violation_mask(q, lower, upper)))
    iterations_completed = 0

    for iteration in range(1, max_iterations + 1):
        step = dls_single_update(
            model_context, q, target_position_arr, target_rotation_arr, cfg, data=data
        )

        last_sigma_min = step.sigma_min
        last_condition_number = step.condition_number
        last_damping = step.damping
        last_violation = step.joint_limit_violation_after_clip

        if step.failure_reason is not None:
            failure_reason = step.failure_reason
            break

        q = step.q_next
        iterations_completed = iteration

        current_pose = forward_kinematics(model_context, q, data=data)
        e, pos_err, orient_err_rad = _pose_error_components(
            target_position_arr,
            target_rotation_arr,
            current_pose.position,
            current_pose.rotation_matrix,
        )
        orient_err_deg = float(np.degrees(orient_err_rad))

        combined = float(np.linalg.norm(weighted_pose_error(e, position_weight, orientation_weight)))
        combined_history.append(combined)
        if record_history:
            history.append(combined)

        candidate_error = combined_normalized_error(pos_err, orient_err_deg)
        if candidate_error < best_error:
            best_error = candidate_error
            best_q = q.copy()
            best_index = iteration
            best_pos_err = pos_err
            best_orient_err_rad = orient_err_rad
            best_orient_err_deg = orient_err_deg

        if pos_err <= position_threshold_m and orient_err_deg <= orientation_threshold_deg:
            success = True
            break

        if len(combined_history) > _STAGNATION_WINDOW:
            old = combined_history[-_STAGNATION_WINDOW - 1]
            new = combined_history[-1]
            improvement = old - new
            if improvement < _STAGNATION_MIN_RELATIVE_IMPROVEMENT * max(old, 1e-9):
                failure_reason = DLSFailureReason.STAGNATION
                break
    else:
        if failure_reason is None:
            failure_reason = DLSFailureReason.MAX_ITERATIONS

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    return DLSResult(
        q_solution=q.copy(),
        success=success,
        iterations=iterations_completed,
        position_error_m=pos_err,
        orientation_error_rad=orient_err_rad,
        orientation_error_deg=orient_err_deg,
        solve_time_ms=elapsed_ms,
        sigma_min=last_sigma_min,
        condition_number=last_condition_number,
        damping=last_damping,
        joint_limit_violation=last_violation,
        minimum_joint_limit_margin=minimum_joint_limit_margin(q, lower, upper),
        failure_reason=None if success else failure_reason,
        error_history=history,
        q_best_iterate=best_q,
        best_iterate_index=best_index,
        best_position_error_m=best_pos_err,
        best_orientation_error_rad=best_orient_err_rad,
        best_orientation_error_deg=best_orient_err_deg,
        best_combined_normalized_error=best_error,
    )
