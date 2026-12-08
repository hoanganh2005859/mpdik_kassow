"""Combined normalized error and continuity penalty (V5 spec section 10).

V6 note: this module is kept **only** for the DLS solver's own internal best-internal-iterate
tracking (``srpdik.dls.solver`` populates ``DLSResult.q_best_iterate`` /
``best_combined_normalized_error`` using the functions below, which predates V6 and V6 does not
change the solver). The V6 rescue-attempt candidate pool does **not** use this module at all: it
ranks each attempt's own final ``result.q_solution`` with a separate, simpler formula
(``srpdik.mpdik_candidate_ranking``), never a log-compressed combined-normalized-error, never a
continuity penalty, and never a ``q_best_iterate``.

This module has no dependency on ``srpdik.dls`` or ``srpdik.envs`` (only ``srpdik.mpdik_constants``
and numpy/math), specifically so ``srpdik.dls.solver`` can import it without a layering cycle.
"""

import math

import numpy as np

from srpdik.mpdik_constants import (
    COMBINED_ERROR_ORIENTATION_SCALE_DEG,
    DISTANCE_ERROR_THRESHOLD_M,
    ORIENTATION_ERROR_THRESHOLD_DEG,
    POSITION_ERROR_SCALE_M,
)

#: epsilon_p / epsilon_o (V5 spec section 10) -- the same single success standard used everywhere
#: else in this package, never redefined independently here.
EPSILON_POSITION_M = DISTANCE_ERROR_THRESHOLD_M
EPSILON_ORIENTATION_DEG = ORIENTATION_ERROR_THRESHOLD_DEG

_LN_POSITION_DENOMINATOR = math.log(POSITION_ERROR_SCALE_M / EPSILON_POSITION_M)
_LN_ORIENTATION_DENOMINATOR = math.log(COMBINED_ERROR_ORIENTATION_SCALE_DEG / EPSILON_ORIENTATION_DEG)


def _clip01(value: float) -> float:
    return float(min(1.0, max(0.0, value)))


def z_position_error(position_error_m: float) -> float:
    """``z_p`` (V5 spec section 10): log-compressed, clipped into ``[0, 1]``.

    Non-finite input (should only occur defensively) maps to the worst-case value 1.0 rather than
    propagating NaN/Inf, so a caller can always trust ``combined_normalized_error`` to be finite.
    """
    if not math.isfinite(position_error_m):
        return 1.0
    ratio = max(float(position_error_m) / EPSILON_POSITION_M, 1.0)
    return _clip01(math.log(ratio) / _LN_POSITION_DENOMINATOR)


def z_orientation_error(orientation_error_deg: float) -> float:
    """``z_o`` (V5 spec section 10): log-compressed, clipped into ``[0, 1]``."""
    if not math.isfinite(orientation_error_deg):
        return 1.0
    ratio = max(float(orientation_error_deg) / EPSILON_ORIENTATION_DEG, 1.0)
    return _clip01(math.log(ratio) / _LN_ORIENTATION_DENOMINATOR)


def combined_normalized_error(position_error_m: float, orientation_error_deg: float) -> float:
    """``E(q) = 0.5 * z_p + 0.5 * z_o`` (V5 spec section 10). Always finite, in ``[0, 1]``."""
    return 0.5 * z_position_error(position_error_m) + 0.5 * z_orientation_error(orientation_error_deg)


def pose_quality(position_error_m: float, orientation_error_deg: float) -> float:
    """``Q(q) = 1 - E(q)`` -- reporting-only pose quality score, in ``[0, 1]``, higher is better."""
    return 1.0 - combined_normalized_error(position_error_m, orientation_error_deg)


def continuity_penalty(
    q: np.ndarray, q_reference_start: np.ndarray, joint_lower: np.ndarray, joint_upper: np.ndarray
) -> float:
    """``C(q)`` (V5 spec section 10): mean squared joint-range-normalized displacement from
    ``q_reference_start`` (the ``q_reference`` value at the *start* of the current waypoint, before
    any baseline or rescue attempt ran). Always finite, clipped into ``[0, 1]``.
    """
    joint_range = np.asarray(joint_upper, dtype=np.float64) - np.asarray(joint_lower, dtype=np.float64)
    delta = (np.asarray(q, dtype=np.float64) - np.asarray(q_reference_start, dtype=np.float64)) / joint_range
    return float(np.clip(np.mean(delta * delta), 0.0, 1.0))


def candidate_ranking_key(
    combined_error: float,
    continuity: float,
    joint_limit_margin: float,
    candidate_index: int,
):
    """The total ordering tuple from V5 spec section 10; lower (via normal tuple comparison) is
    better::

        (combined_normalized_error, continuity_penalty, -minimum_joint_limit_margin, candidate_index)

    ``candidate_index`` breaks any remaining tie in favor of the candidate that appeared earlier
    (0 = the mandatory DLS baseline, 1..1000 = the PPO rescue attempt that produced it).
    """
    return (float(combined_error), float(continuity), -float(joint_limit_margin), int(candidate_index))
