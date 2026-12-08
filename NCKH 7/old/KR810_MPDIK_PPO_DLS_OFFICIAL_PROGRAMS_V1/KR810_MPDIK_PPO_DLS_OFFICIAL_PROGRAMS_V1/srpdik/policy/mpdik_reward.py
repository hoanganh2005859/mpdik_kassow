"""MPDIK paper reward: ``Reward = TCR + TPR`` (prompt section 7 / Yu & Tan reward design).

No paired SR-PPO baseline reward, rescue/degradation terms, action penalty, safety-fallback
penalty, margin penalty, sigma penalty, or smoothness reward is used here -- this module computes
only the paper's own per-cycle reward from the current and previous-minimum pose errors.

All angle math funnels through ``srpdik.kinematics.pose_error.orientation_geodesic_angle``, which
already implements ``theta = arccos(clip((tr(R1^T R2) - 1) / 2, -1, 1))`` -- the same clamped
trace formula the paper's orientation-error section specifies -- so no second implementation of
that formula exists in this codebase.
"""

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from srpdik.exceptions import SRPDIKError
from srpdik.kinematics.pose_error import orientation_geodesic_angle, position_error_norm
from srpdik.mpdik_constants import (
    DEFAULT_INCOMPLETE_TCR,
    DISTANCE_ERROR_THRESHOLD_M,
    INITIAL_MDE_M,
    INITIAL_MOE,
    ORIENTATION_ERROR_THRESHOLD_DEG,
    TIMEOUT_REWARD,
)


class MPDIKRewardError(SRPDIKError):
    """Raised when a reward computation would produce a non-finite total."""


#: Orientation-error-threshold-in-radians -> cosine-distance conversion, done once at import time
#: since it depends only on the locked paper constant, never on a runtime value.
_OET_ANGLE_RAD = math.radians(ORIENTATION_ERROR_THRESHOLD_DEG)
OET = 1.0 - math.cos(_OET_ANGLE_RAD / 2.0)
DET = DISTANCE_ERROR_THRESHOLD_M
#: Combined completion-error threshold ET = DET * (1 + OET) + OET (prompt section 7.1).
ET = DET * (1.0 + OET) + OET

_DPR_INCREASE_DAMPING = 0.25
_OPR_INCREASE_DAMPING = 0.25
_OPR_WEIGHT = 0.425
_TPR_DIVISOR = 10.0


def orientation_error_from_rotations(R_target: np.ndarray, R_current: np.ndarray):
    """``(OE, theta_rad, theta_deg)`` for a target/current rotation pair (prompt section 6.2).

    ``theta`` is the geodesic angle in ``[0, pi]``; ``OE = 1 - cos(theta / 2)`` is the
    cosine-distance orientation error used for both the 18-D observation and the reward.
    """
    theta_rad = orientation_geodesic_angle(R_target, R_current)
    oe = 1.0 - math.cos(theta_rad / 2.0)
    return float(oe), float(theta_rad), float(math.degrees(theta_rad))


def distance_error(target_position: np.ndarray, current_position: np.ndarray) -> float:
    """``DE`` in meters (prompt section 6.1)."""
    return position_error_norm(target_position, current_position)


def error_final(distance_error_m: float, orientation_error: float) -> float:
    """``EF = DE * (1 + OE) + OE`` (prompt section 7.1)."""
    aoe = 1.0 + orientation_error
    return float(distance_error_m * aoe + orientation_error)


def is_target_complete(distance_error_m: float, theta_deg: float) -> bool:
    """Simultaneous success condition: ``DE <= DET`` and ``theta_deg <= 0.001 deg``.

    Never substituted with ``EF <= ET`` alone (prompt section 7.1 is explicit that the two
    conditions must hold together, not that the combined-error threshold implies them).
    """
    return bool(distance_error_m <= DET and theta_deg <= ORIENTATION_ERROR_THRESHOLD_DEG)


def task_completion_reward(
    *, done: bool, ef: float, incomplete_value: float = DEFAULT_INCOMPLETE_TCR
) -> float:
    """``TCR`` (prompt section 7.2). ``incomplete_value`` defaults to the paper's ``-0.003``."""
    if done:
        return float(3.0 + (ET - ef) * 1.0e6)
    return float(incomplete_value)


def _proximity_term(minimum_prev: float, current: float, increase_damping: float) -> float:
    """One of DPR/OPR (prompt section 7.3): improvement rewarded in full, regression damped."""
    if minimum_prev < current:
        return float(increase_damping * (minimum_prev - current))
    if minimum_prev > current:
        return float(minimum_prev - current)
    return 0.0


def target_proximity_reward(
    *,
    mde_prev: float,
    moe_prev: float,
    distance_error_m: float,
    orientation_error: float,
) -> "TargetProximityBreakdown":
    """``TPR = (DPR + 0.425 * OPR) / 10`` (prompt section 7.3).

    Uses the *previous* minima (before this cycle's update), per the prompt's explicit
    implementation-order decision recorded in ``reports/PAPER_COMPATIBILITY_NOTES.md`` #3.
    """
    dpr = _proximity_term(mde_prev, distance_error_m, _DPR_INCREASE_DAMPING)
    opr = _proximity_term(moe_prev, orientation_error, _OPR_INCREASE_DAMPING)
    tpr = (dpr + _OPR_WEIGHT * opr) / _TPR_DIVISOR
    return TargetProximityBreakdown(dpr=dpr, opr=opr, tpr=tpr)


@dataclass(frozen=True)
class TargetProximityBreakdown:
    dpr: float
    opr: float
    tpr: float


def update_minima(mde_prev: float, moe_prev: float, distance_error_m: float, orientation_error: float):
    """``MDE <- min(MDE_prev, DE)``, ``MOE <- min(MOE_prev, OE)`` -- computed *after* TPR."""
    return float(min(mde_prev, distance_error_m)), float(min(moe_prev, orientation_error))


@dataclass(frozen=True)
class MPDIKRewardBreakdown:
    """Everything a step's ``info["reward"]`` needs, plus the scalar total."""

    ef: float
    et: float
    done: bool
    timed_out: bool
    tcr: float
    dpr: float
    opr: float
    tpr: float
    total: float
    mde_next: float
    moe_next: float

    def as_info(self) -> dict:
        return {
            "EF": self.ef,
            "ET": self.et,
            "done": self.done,
            "timed_out": self.timed_out,
            "TCR": self.tcr,
            "DPR": self.dpr,
            "OPR": self.opr,
            "TPR": self.tpr,
            "total_reward": self.total,
            "MDE_next": self.mde_next,
            "MOE_next": self.moe_next,
        }


def compute_mpdik_reward(
    *,
    distance_error_m: float,
    orientation_error: float,
    theta_deg: float,
    mde_prev: float,
    moe_prev: float,
    timed_out: bool,
    incomplete_value: float = DEFAULT_INCOMPLETE_TCR,
) -> MPDIKRewardBreakdown:
    """The full per-cycle MPDIK reward (prompt section 7 / 7.4).

    ``timed_out`` is decided by the caller from the target-step budget; when true the total is
    forced to ``-3.0`` regardless of TCR/TPR (prompt section 7.4), and the target is not counted
    as complete.
    """
    if not (np.isfinite(distance_error_m) and np.isfinite(orientation_error) and np.isfinite(theta_deg)):
        raise MPDIKRewardError(
            "reward inputs must be finite "
            f"(DE={distance_error_m}, OE={orientation_error}, theta_deg={theta_deg})"
        )

    done = is_target_complete(distance_error_m, theta_deg)
    ef = error_final(distance_error_m, orientation_error)
    tcr = task_completion_reward(done=done, ef=ef, incomplete_value=incomplete_value)

    proximity = target_proximity_reward(
        mde_prev=mde_prev,
        moe_prev=moe_prev,
        distance_error_m=distance_error_m,
        orientation_error=orientation_error,
    )
    mde_next, moe_next = update_minima(mde_prev, moe_prev, distance_error_m, orientation_error)

    total = tcr + proximity.tpr
    if timed_out and not done:
        total = TIMEOUT_REWARD

    if not np.isfinite(total):
        raise MPDIKRewardError(f"computed non-finite total reward: {total}")

    return MPDIKRewardBreakdown(
        ef=float(ef),
        et=float(ET),
        done=bool(done),
        timed_out=bool(timed_out and not done),
        tcr=float(tcr),
        dpr=float(proximity.dpr),
        opr=float(proximity.opr),
        tpr=float(proximity.tpr),
        total=float(total),
        mde_next=float(mde_next),
        moe_next=float(moe_next),
    )


def new_target_minima() -> "tuple[float, float]":
    """``(MDE, MOE)`` reset for a brand-new target/waypoint (prompt section 7.3)."""
    return float(INITIAL_MDE_M), float(INITIAL_MOE)
