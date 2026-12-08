"""Sequential, warm-start DLS trajectory tracking and per-trial/per-waypoint scoring.

Implements the single tracking protocol this package supports: for each trial, seed the locked
DLS solver from ``q_initial[trial]`` and solve the 200 waypoints of that trial's trajectory in
order, carrying the previous waypoint's joint solution forward as the seed for the next waypoint.
The seed is never reset to ``q_initial`` mid-trial, waypoints are never solved in isolation, and
a trial is never stopped early on its first failed waypoint.
"""

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from srpdik.dls.solver import solve_dls_until_converged
from srpdik.dls.standard_success import standard_success_from_errors
from srpdik.exceptions import SRPDIKError
from srpdik.kinematics.model_loader import ModelContext
from srpdik.kinematics.quaternion_utils import quaternion_wxyz_to_matrix

WAYPOINTS_PER_TRIAL = 200


class DLSConsistencyError(SRPDIKError):
    """Raised when a solver result's own success flag disagrees with the standard success test."""


@dataclass
class WaypointRecord:
    """One row of the eventual ``waypoint_results_126000.csv``."""

    trial_index: int
    waypoint_index: int
    position_error_m: float
    orientation_error_rad: float
    orientation_error_deg: float
    standard_success: bool
    solver_success: bool
    iterations: int
    solve_time_ms: float
    sigma_min: float
    damping: float
    failure_reason: Optional[str]
    fatal: bool = False
    #: The joint vector the solver returned for this waypoint, shape (7,), or None when the
    #: waypoint was never attempted or produced a non-finite solution. REPLAY ADDITION: the
    #: upstream package computed this (it is the warm-start seed for the next waypoint) and then
    #: discarded it, which makes a recorded DLS trajectory impossible to replay in 3D. Nothing
    #: about the solve, the error metrics or the success test is affected by keeping it.
    q_solution: Optional[np.ndarray] = None

    @property
    def position_error_mm(self) -> float:
        return self.position_error_m * 1000.0


@dataclass
class TrialResult:
    """The full 200-waypoint outcome of one trial, plus its aggregate view."""

    trial_index: int
    waypoints: List[WaypointRecord] = field(default_factory=list)
    fatal_waypoint_index: Optional[int] = None

    @property
    def successful_waypoints(self) -> int:
        return sum(1 for w in self.waypoints if w.standard_success)

    @property
    def failed_waypoints(self) -> int:
        return len(self.waypoints) - self.successful_waypoints

    @property
    def complete_trajectory_success(self) -> bool:
        return len(self.waypoints) == WAYPOINTS_PER_TRIAL and all(
            w.standard_success for w in self.waypoints
        )

    @property
    def first_failed_waypoint(self) -> int:
        for w in self.waypoints:
            if not w.standard_success:
                return w.waypoint_index
        return -1


def evaluate_trial(
    model_context: ModelContext,
    dls_config: dict,
    trial_index: int,
    q_initial: np.ndarray,
    target_position: np.ndarray,
    target_quaternion_wxyz: np.ndarray,
) -> TrialResult:
    """Run the full 200-waypoint, warm-start DLS tracking sequence for one trial.

    ``target_position`` has shape (200, 3); ``target_quaternion_wxyz`` has shape (200, 4), wxyz
    order, converted to a rotation matrix via ``srpdik.kinematics.quaternion_utils`` (never
    renormalized, negated, or reordered beyond what that conversion already does).

    A waypoint whose solver result carries a non-finite ``q_solution`` is fatal (this cannot
    happen given the pinned solver's own invariants, but is handled defensively rather than
    assumed away): it and every remaining waypoint of the trial are recorded with infinite error
    and ``standard_success = False`` -- never a fabricated zero -- and no further solves are
    attempted for this trial.
    """
    q_seed = np.asarray(q_initial, dtype=np.float64).copy()
    records: List[WaypointRecord] = []
    fatal_index: Optional[int] = None

    for k in range(WAYPOINTS_PER_TRIAL):
        if fatal_index is not None:
            records.append(
                WaypointRecord(
                    trial_index=trial_index,
                    waypoint_index=k,
                    position_error_m=float("inf"),
                    orientation_error_rad=float("inf"),
                    orientation_error_deg=float("inf"),
                    standard_success=False,
                    solver_success=False,
                    iterations=0,
                    solve_time_ms=0.0,
                    sigma_min=0.0,
                    damping=0.0,
                    failure_reason="unattempted_after_fatal",
                    fatal=True,
                )
            )
            continue

        target_position_k = np.asarray(target_position[k], dtype=np.float64)
        target_rotation_k = quaternion_wxyz_to_matrix(
            np.asarray(target_quaternion_wxyz[k], dtype=np.float64)
        )

        result = solve_dls_until_converged(
            model_context, q_seed, target_position_k, target_rotation_k, dls_config
        )

        standard_success = standard_success_from_errors(
            result.position_error_m, result.orientation_error_deg
        )
        if bool(result.success) != standard_success:
            raise DLSConsistencyError(
                "solver success flag disagrees with the standard success test at "
                f"trial_index={trial_index}, waypoint_index={k}: "
                f"result.success={result.success}, standard_success={standard_success}, "
                f"position_error_m={result.position_error_m}, "
                f"orientation_error_deg={result.orientation_error_deg}"
            )

        is_finite = result.is_finite()
        records.append(
            WaypointRecord(
                trial_index=trial_index,
                waypoint_index=k,
                position_error_m=result.position_error_m,
                orientation_error_rad=result.orientation_error_rad,
                orientation_error_deg=result.orientation_error_deg,
                standard_success=standard_success,
                solver_success=bool(result.success),
                iterations=result.iterations,
                solve_time_ms=result.solve_time_ms,
                sigma_min=result.sigma_min,
                damping=result.damping,
                failure_reason=result.failure_reason if is_finite else "non_finite_q_solution",
                fatal=not is_finite,
                q_solution=np.asarray(result.q_solution, dtype=np.float64).copy()
                if is_finite
                else None,
            )
        )

        if not is_finite:
            fatal_index = k
            continue

        q_seed = result.q_solution

    return TrialResult(trial_index=trial_index, waypoints=records, fatal_waypoint_index=fatal_index)
