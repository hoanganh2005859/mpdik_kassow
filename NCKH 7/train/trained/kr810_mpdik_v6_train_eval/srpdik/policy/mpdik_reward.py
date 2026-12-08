"""MPDIK-V6 reward: ``Reward = TCR + TPR``. V6 keeps the exact formula and coefficients of the
``kr810_mpdik_v3`` / paper reward, but this module is a refactored V6 rewrite (not a
byte-identical copy of ``kr810_mpdik_v3/srpdik/policy/mpdik_reward.py`` -- the file hashes differ)
that additionally enforces finite-input/finite-output safety (V6 spec section 9 / prompt section 7
/ Yu & Tan reward design).

Computed **only for a PPO rescue attempt** -- a baseline-success waypoint never produces a PPO
reward or a PPO transition at all (V6 spec section 4). No paired SR-PPO baseline reward,
degradation term, duplicate-action penalty, continuity penalty, precision bonus, or attempt-
progress term is used here (those were V5-only and are not reintroduced): this module computes
only the paper's own per-attempt reward from the current and previous-minimum pose errors.

All angle math funnels through ``srpdik.kinematics.pose_error.orientation_geodesic_angle``, which
already implements ``theta = arccos(clip((tr(R1^T R2) - 1) / 2, -1, 1))`` -- the same clamped
trace formula the paper's orientation-error section specifies -- so no second implementation of
that formula exists in this codebase.

Every coefficient (0.25 damping, 0.425 OPR weight, /10 TPR divisor, TCR base 3.0 + 1e6 scaling,
incomplete -0.003, timeout -3.0) and the MDE/MOE initial minima (0.85 / 2.0) match ``kr810_mpdik_v3``
exactly in value and formula, though the surrounding code has been refactored (not byte-identical
at the file level). Both completion thresholds come from ``srpdik.mpdik_constants``, itself read
from ``configs/standard.json`` (0.0001 m / 0.1 deg) -- the same single source of truth
``solve_dls_until_converged`` stops on.
"""

import math
from dataclasses import dataclass

import numpy as np

from srpdik.exceptions import SRPDIKError
from srpdik.kinematics.pose_error import orientation_geodesic_angle, position_error_norm
from srpdik.mpdik_constants import (
    DEFAULT_INCOMPLETE_TCR,
    DISTANCE_ERROR_THRESHOLD_M,
    INITIAL_MDE_M,
    INITIAL_MOE,
    ORIENTATION_ERROR_THRESHOLD_DEG,
    ORIENTATION_WEIGHT,
    PROXIMITY_DIVISOR,
    REGRESSION_DAMPING,
    SUCCESS_BASE,
    SUCCESS_SCALE,
    TIMEOUT_REWARD,
)


class MPDIKRewardError(SRPDIKError):
    """Raised when a reward computation would produce a non-finite total."""


#: Orientation-error-threshold-in-radians -> cosine-distance conversion, done once at import time
#: since it depends only on the locked standard (configs/standard.json), never on a runtime value.
#: theta_standard_rad = radians(0.1); OET = 1 - cos(theta_standard_rad / 2).
_OET_ANGLE_RAD = math.radians(ORIENTATION_ERROR_THRESHOLD_DEG)
OET = 1.0 - math.cos(_OET_ANGLE_RAD / 2.0)
DET = DISTANCE_ERROR_THRESHOLD_M
#: AOE_threshold = 1 + OET; combined completion-error threshold ET = DET * AOE_threshold + OET.
AOE_THRESHOLD = 1.0 + OET
ET = DET * AOE_THRESHOLD + OET

_DPR_INCREASE_DAMPING = REGRESSION_DAMPING
_OPR_INCREASE_DAMPING = REGRESSION_DAMPING
_OPR_WEIGHT = ORIENTATION_WEIGHT
_TPR_DIVISOR = PROXIMITY_DIVISOR


def orientation_error_from_rotations(R_target: np.ndarray, R_current: np.ndarray):
    """``(OE, theta_rad, theta_deg)`` for a target/current rotation pair (V6 spec section 9.2).

    ``theta`` is the geodesic angle in ``[0, pi]``; ``OE = 1 - cos(theta / 2)`` is the
    cosine-distance orientation error used for the reward.
    """
    theta_rad = orientation_geodesic_angle(R_target, R_current)
    oe = 1.0 - math.cos(theta_rad / 2.0)
    return float(oe), float(theta_rad), float(math.degrees(theta_rad))


def orientation_error_from_theta_rad(theta_rad: float) -> float:
    """``OE = 1 - cos(theta / 2)`` directly from an already-known geodesic angle (radians)."""
    return float(1.0 - math.cos(float(theta_rad) / 2.0))


def distance_error(target_position: np.ndarray, current_position: np.ndarray) -> float:
    """``DE`` in meters (V6 spec section 9.2)."""
    return position_error_norm(target_position, current_position)


def error_final(distance_error_m: float, orientation_error: float) -> float:
    """``EF = DE * (1 + OE) + OE`` (V6 spec section 9.2)."""
    aoe = 1.0 + orientation_error
    return float(distance_error_m * aoe + orientation_error)


def is_target_complete(distance_error_m: float, theta_deg: float) -> bool:
    """The single standard: ``DE <= 0.0001 m`` and ``theta_deg <= 0.1 deg``, both required.

    Both thresholds come from ``configs/standard.json`` via ``srpdik.mpdik_constants``; this is
    the same predicate ``solve_dls_until_converged`` uses to stop (``srpdik.dls.standard_success``).

    Never substituted with ``EF <= ET`` alone (the two conditions must hold together, not that
    the combined-error threshold implies them).
    """
    if not (np.isfinite(distance_error_m) and np.isfinite(theta_deg)):
        return False
    return bool(distance_error_m <= DET and theta_deg <= ORIENTATION_ERROR_THRESHOLD_DEG)


def task_completion_reward(
    *, done: bool, ef: float, incomplete_value: float = DEFAULT_INCOMPLETE_TCR
) -> float:
    """``TCR`` (V6 spec section 9.3). ``incomplete_value`` defaults to the paper's ``-0.003``."""
    if done:
        return float(SUCCESS_BASE + (ET - ef) * SUCCESS_SCALE)
    return float(incomplete_value)


def _proximity_term(minimum_prev: float, current: float, increase_damping: float) -> float:
    """One of DPR/OPR (V6 spec section 9.4): improvement rewarded in full, regression damped."""
    if minimum_prev < current:
        return float(increase_damping * (minimum_prev - current))
    if minimum_prev > current:
        return float(minimum_prev - current)
    return 0.0


@dataclass(frozen=True)
class TargetProximityBreakdown:
    dpr: float
    opr: float
    tpr: float


def target_proximity_reward(
    *,
    mde_prev: float,
    moe_prev: float,
    distance_error_m: float,
    orientation_error: float,
) -> TargetProximityBreakdown:
    """``TPR = (DPR + 0.425 * OPR) / 10`` (V6 spec section 9.4).

    Uses the *previous* minima (before this attempt's update) -- MDE/MOE are only updated after
    TCR and TPR have both been computed (V6 spec section 9.5).
    """
    dpr = _proximity_term(mde_prev, distance_error_m, _DPR_INCREASE_DAMPING)
    opr = _proximity_term(moe_prev, orientation_error, _OPR_INCREASE_DAMPING)
    tpr = (dpr + _OPR_WEIGHT * opr) / _TPR_DIVISOR
    return TargetProximityBreakdown(dpr=dpr, opr=opr, tpr=tpr)


def update_minima(mde_prev: float, moe_prev: float, distance_error_m: float, orientation_error: float):
    """``MDE <- min(MDE_prev, DE)``, ``MOE <- min(MOE_prev, OE)`` -- computed *after* TPR."""
    return float(min(mde_prev, distance_error_m)), float(min(moe_prev, orientation_error))


@dataclass(frozen=True)
class MPDIKRewardBreakdown:
    """Everything a rescue attempt's ``info`` needs, plus the scalar total (V6 spec section 9)."""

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
    """The full per-attempt MPDIK reward (V6 spec section 9 / 9.5).

    ``timed_out`` is decided by the caller (``attempt_index >= 1000``); when true and the attempt
    did *not* reach the completion standard, the total is forced to ``-3.0`` regardless of
    TCR/TPR (V6 spec section 9.6). A ``timed_out`` attempt that *did* reach the standard keeps its
    success reward unchanged -- the timeout override never fires when ``done`` is true.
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
    """``(MDE, MOE)`` reset for a brand-new waypoint's rescue (V6 spec section 9.4)."""
    return float(INITIAL_MDE_M), float(INITIAL_MOE)
