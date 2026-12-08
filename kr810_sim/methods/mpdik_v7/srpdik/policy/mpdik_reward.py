"""MPDIK-V7 reward: ``total = TCR_bounded + TPR_normalized + r_attempt + r_continuity``.

V7 is the **reward-only** revision of V6 (``kr810_mpdik_v6``): this module replaces V6's
``srpdik.policy.mpdik_reward`` (the unbounded paper ``TCR + TPR`` formula) entirely. Nothing about
*when* the reward is computed changes -- still exactly once per PPO rescue attempt, after that
attempt's own full DLS solve, never for a baseline-success waypoint (V7 spec section 7 / V6 spec
section 4). See ``REWARD_V7.md`` for the full rationale behind every design choice below.

What changed from V6, in one paragraph: errors are normalized by the same success thresholds used
everywhere else in this package (``ep = distance_error_m / DET``, ``eo =
orientation_error_deg / OET``) instead of V6's raw-meter/raw-degree ``EF`` combination; the success
term is bounded to ``[5.0, 7.0]`` instead of scaling by ``1e6``; position and orientation get equal
progress weight (V6 weighted orientation by 0.425); the target-proximity anchor (``best_ep`` /
``best_eo``) is seeded from the *actual* pre-rescue state (``q_waypoint_start`` and the failed
baseline's own errors) instead of V6's fixed ``MDE=0.85``/``MOE=2.0``; the per-attempt penalty
(``-0.003``) is its own term (``r_attempt``) rather than folded into TCR; and a new bounded
continuity term (``r_continuity``) penalizes a large joint-space jump over one rescue attempt's
full DLS solve. RMSE is never read here -- it is an evaluation-only aggregate, computed by
``kr810_mpdik.reporting`` over completed waypoints, never by this module.

All angle math funnels through ``srpdik.kinematics.pose_error.orientation_geodesic_angle``
upstream of this module (in the DLS solver / env), so no second implementation of the geodesic
angle formula exists here; this module only ever receives an already-computed
``orientation_error_deg``.
"""

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from srpdik.exceptions import SRPDIKError
from srpdik.mpdik_constants import (
    CONTINUITY_CLIP,
    CONTINUITY_WEIGHT,
    DISTANCE_ERROR_THRESHOLD_M,
    INCOMPLETE_ATTEMPT_PENALTY,
    ORIENTATION_ERROR_THRESHOLD_DEG,
    ORIENTATION_PROGRESS_WEIGHT,
    POSITION_PROGRESS_WEIGHT,
    PROGRESS_CLIP,
    REGRESSION_DAMPING,
    SUCCESS_BASE,
    SUCCESS_PRECISION_BONUS,
    TIMEOUT_REWARD,
)


class MPDIKRewardError(SRPDIKError):
    """Raised when a reward computation would produce a non-finite total, or receives a
    non-finite input that has no defined finite fallback (V7 spec section 4.7/4.8)."""


#: The single success standard (configs/standard.json), never redefined here. ``ep``/``eo`` are
#: this module's own normalized-error names: ``ep = distance_error_m / DET``,
#: ``eo = orientation_error_deg / OET`` (V7 spec section 4.1). ``ep == 1`` means "exactly at the
#: 0.1 mm position threshold"; ``eo == 1`` means "exactly at the 0.1 deg orientation threshold".
DET = DISTANCE_ERROR_THRESHOLD_M
OET = ORIENTATION_ERROR_THRESHOLD_DEG


def normalized_position_error(distance_error_m: float) -> float:
    """``ep = distance_error_m / DET`` (V7 spec section 4.1)."""
    return float(distance_error_m) / DET


def normalized_orientation_error(orientation_error_deg: float) -> float:
    """``eo = orientation_error_deg / OET`` (V7 spec section 4.1)."""
    return float(orientation_error_deg) / OET


def is_target_complete(distance_error_m: float, orientation_error_deg: float) -> bool:
    """The single standard: ``distance_error_m <= DET`` and ``orientation_error_deg <= OET``, both
    required -- exactly ``ep <= 1 and eo <= 1`` (V7 spec section 4.1), the same predicate
    ``solve_dls_until_converged`` uses to stop (``srpdik.dls.standard_success``). Never substituted
    with a single combined-error threshold.
    """
    if not (np.isfinite(distance_error_m) and np.isfinite(orientation_error_deg)):
        return False
    return bool(distance_error_m <= DET and orientation_error_deg <= OET)


def initial_best_errors(
    *, ep_start: float, eo_start: float, ep_baseline: float, eo_baseline: float
) -> Tuple[float, float]:
    """``(best_ep, best_eo)`` for a brand-new waypoint's rescue (V7 spec section 4.2).

    ``ep_start``/``eo_start`` are the normalized errors of ``q_waypoint_start`` itself (the state
    PPO's first rescue observation is built from); ``ep_baseline``/``eo_baseline`` are the
    normalized errors of the failed mandatory DLS baseline's own final solution. Only finite
    baseline values are used -- if the baseline result is not finite, ``best_ep``/``best_eo`` fall
    back to the start-state values alone. This is only a reward anchor: ``q_baseline`` itself is
    never passed to PPO and never changes the failure-propagation policy.
    """
    if math.isfinite(ep_baseline) and math.isfinite(eo_baseline):
        best_ep = min(float(ep_start), float(ep_baseline))
        best_eo = min(float(eo_start), float(eo_baseline))
    else:
        best_ep = float(ep_start)
        best_eo = float(eo_start)
    return best_ep, best_eo


def _shape(progress: float) -> float:
    """``shape(progress)`` (V7 spec section 4.3): full credit for improvement, damped credit
    (0.25x) for regression, both clipped to ``[-PROGRESS_CLIP, PROGRESS_CLIP]`` first.
    """
    clipped = float(np.clip(progress, -PROGRESS_CLIP, PROGRESS_CLIP))
    if clipped >= 0.0:
        return clipped
    return float(REGRESSION_DAMPING * clipped)


@dataclass(frozen=True)
class TargetProgressBreakdown:
    position_progress: float
    orientation_progress: float
    tpr_position: float
    tpr_orientation: float
    tpr_normalized: float


def target_progress_reward(
    *, best_ep: float, best_eo: float, ep: float, eo: float
) -> TargetProgressBreakdown:
    """``TPR_normalized = TPR_position + TPR_orientation`` (V7 spec section 4.3).

    Uses the *previous* best (before this attempt's update) -- ``best_ep``/``best_eo`` are only
    updated after this attempt's reward has been computed (V7 spec section 4.3, last line).
    Theoretical range: ``TPR_position``/``TPR_orientation`` in ``[-0.25, 1.0]`` each,
    ``TPR_normalized`` in ``[-0.5, 2.0]``.
    """
    position_progress = (float(best_ep) - float(ep)) / max(float(best_ep), 1.0)
    orientation_progress = (float(best_eo) - float(eo)) / max(float(best_eo), 1.0)
    tpr_position = POSITION_PROGRESS_WEIGHT * _shape(position_progress)
    tpr_orientation = ORIENTATION_PROGRESS_WEIGHT * _shape(orientation_progress)
    return TargetProgressBreakdown(
        position_progress=float(position_progress),
        orientation_progress=float(orientation_progress),
        tpr_position=float(tpr_position),
        tpr_orientation=float(tpr_orientation),
        tpr_normalized=float(tpr_position + tpr_orientation),
    )


def update_best_errors(best_ep: float, best_eo: float, ep: float, eo: float) -> Tuple[float, float]:
    """``best_ep <- min(best_ep, ep)``, ``best_eo <- min(best_eo, eo)`` -- computed *after* TPR."""
    return float(min(best_ep, ep)), float(min(best_eo, eo))


def task_completion_reward(*, done: bool, ep: float, eo: float) -> float:
    """``TCR_bounded`` (V7 spec section 4.4). ``0.0`` on any non-success attempt; on success,
    ``SUCCESS_BASE + SUCCESS_PRECISION_BONUS * (1 - clip(E, 0, 1))`` where ``E = max(ep, eo)`` --
    bounded to ``[SUCCESS_BASE, SUCCESS_BASE + SUCCESS_PRECISION_BONUS] == [5.0, 7.0]``.
    """
    if not done:
        return 0.0
    combined = max(float(ep), float(eo))
    return float(SUCCESS_BASE + SUCCESS_PRECISION_BONUS * (1.0 - float(np.clip(combined, 0.0, 1.0))))


def attempt_reward(*, done: bool) -> float:
    """``r_attempt`` (V7 spec section 4.5): ``0.0`` on success, ``INCOMPLETE_ATTEMPT_PENALTY``
    (``-0.003``) otherwise. Never combined with any other per-attempt penalty.
    """
    return 0.0 if done else float(INCOMPLETE_ATTEMPT_PENALTY)


def continuity_metric_of(
    q_eval: np.ndarray, q_waypoint_start: np.ndarray, joint_lower: np.ndarray, joint_upper: np.ndarray
) -> float:
    """``continuity_metric`` (V7 spec section 4.6): RMS of the joint-range-normalized displacement
    from ``q_waypoint_start`` to ``q_eval`` (the rescue attempt's own final DLS solution, or the
    unchanged ``q_current`` on a non-finite attempt), clipped to ``[0, CONTINUITY_CLIP]``.
    """
    joint_range = np.maximum(
        np.asarray(joint_upper, dtype=np.float64) - np.asarray(joint_lower, dtype=np.float64), 1e-8
    )
    normalized_delta = (
        np.asarray(q_eval, dtype=np.float64) - np.asarray(q_waypoint_start, dtype=np.float64)
    ) / joint_range
    metric = float(np.sqrt(np.mean(normalized_delta * normalized_delta)))
    return float(np.clip(metric, 0.0, CONTINUITY_CLIP))


def continuity_reward(continuity_metric: float) -> float:
    """``r_continuity = -CONTINUITY_WEIGHT * continuity_metric`` (V7 spec section 4.6). Bounded to
    ``[-CONTINUITY_WEIGHT, 0] == [-0.2, 0]``.
    """
    return float(-CONTINUITY_WEIGHT * float(continuity_metric))


@dataclass(frozen=True)
class MPDIKRewardBreakdown:
    """Everything a rescue attempt's ``info`` needs, plus the scalar total (V7 spec section 6)."""

    normalized_position_error: float
    normalized_orientation_error: float
    combined_normalized_error: float
    best_position_error_prev: float
    best_orientation_error_prev: float
    position_progress: float
    orientation_progress: float
    tpr_position: float
    tpr_orientation: float
    tpr_normalized: float
    tcr_bounded: float
    r_attempt: float
    continuity_metric: float
    r_continuity: float
    total: float
    done: bool
    timed_out: bool
    best_position_error_next: float
    best_orientation_error_next: float

    def as_info(self) -> dict:
        return {
            "normalized_position_error": self.normalized_position_error,
            "normalized_orientation_error": self.normalized_orientation_error,
            "combined_normalized_error": self.combined_normalized_error,
            "best_position_error_prev": self.best_position_error_prev,
            "best_orientation_error_prev": self.best_orientation_error_prev,
            "position_progress": self.position_progress,
            "orientation_progress": self.orientation_progress,
            "TPR_position": self.tpr_position,
            "TPR_orientation": self.tpr_orientation,
            "TPR_normalized": self.tpr_normalized,
            "TCR_bounded": self.tcr_bounded,
            "r_attempt": self.r_attempt,
            "continuity_metric": self.continuity_metric,
            "r_continuity": self.r_continuity,
            "total_reward": self.total,
            "done": self.done,
            "timed_out": self.timed_out,
            "best_position_error_next": self.best_position_error_next,
            "best_orientation_error_next": self.best_orientation_error_next,
            # V6-reporting-compatible aliases (V7 spec section 6): kept ONLY so a downstream
            # reader still expecting the old short key names finds a value; the schema those keys
            # describe is the V7 bounded/normalized one, named explicitly by reward_schema_version.
            "TCR": self.tcr_bounded,
            "TPR": self.tpr_normalized,
        }


def compute_mpdik_reward(
    *,
    distance_error_m: float,
    orientation_error_deg: float,
    best_ep: float,
    best_eo: float,
    q_eval: np.ndarray,
    q_waypoint_start: np.ndarray,
    joint_lower: np.ndarray,
    joint_upper: np.ndarray,
    timed_out: bool,
) -> MPDIKRewardBreakdown:
    """The full per-attempt MPDIK-V7 reward (V7 spec section 4.7).

    ``timed_out`` is decided by the caller (``attempt_index >= max_attempts``); when true and the
    attempt did *not* reach the completion standard, the total is forced to ``TIMEOUT_REWARD``
    (``-3.0``) regardless of every other term. A ``timed_out`` attempt that *did* reach the
    standard keeps its success reward unchanged -- the timeout override never fires when ``done``
    is true (V7 spec section 4.7).
    """
    if not (np.isfinite(distance_error_m) and np.isfinite(orientation_error_deg)):
        raise MPDIKRewardError(
            "reward inputs must be finite "
            f"(distance_error_m={distance_error_m}, orientation_error_deg={orientation_error_deg})"
        )
    if not (np.isfinite(best_ep) and np.isfinite(best_eo)):
        raise MPDIKRewardError(f"best_ep/best_eo must be finite (best_ep={best_ep}, best_eo={best_eo})")

    ep = normalized_position_error(distance_error_m)
    eo = normalized_orientation_error(orientation_error_deg)
    done = is_target_complete(distance_error_m, orientation_error_deg)

    progress = target_progress_reward(best_ep=best_ep, best_eo=best_eo, ep=ep, eo=eo)
    tcr = task_completion_reward(done=done, ep=ep, eo=eo)
    r_att = attempt_reward(done=done)

    continuity_metric = continuity_metric_of(q_eval, q_waypoint_start, joint_lower, joint_upper)
    r_cont = continuity_reward(continuity_metric)

    best_ep_next, best_eo_next = update_best_errors(best_ep, best_eo, ep, eo)

    total = tcr + progress.tpr_normalized + r_att + r_cont
    is_timeout = bool(timed_out and not done)
    if is_timeout:
        total = TIMEOUT_REWARD

    if not np.isfinite(total):
        raise MPDIKRewardError(f"computed non-finite total reward: {total}")

    return MPDIKRewardBreakdown(
        normalized_position_error=float(ep),
        normalized_orientation_error=float(eo),
        combined_normalized_error=float(max(ep, eo)),
        best_position_error_prev=float(best_ep),
        best_orientation_error_prev=float(best_eo),
        position_progress=progress.position_progress,
        orientation_progress=progress.orientation_progress,
        tpr_position=progress.tpr_position,
        tpr_orientation=progress.tpr_orientation,
        tpr_normalized=progress.tpr_normalized,
        tcr_bounded=float(tcr),
        r_attempt=float(r_att),
        continuity_metric=float(continuity_metric),
        r_continuity=float(r_cont),
        total=float(total),
        done=bool(done),
        timed_out=is_timeout,
        best_position_error_next=float(best_ep_next),
        best_orientation_error_next=float(best_eo_next),
    )
