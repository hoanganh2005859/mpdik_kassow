"""Rescue candidate ranking (V6 spec section 7).

Only full-DLS rescue attempts with a *finite* final ``result.q_solution`` ever enter the
candidate pool for a waypoint -- never the mandatory DLS baseline (discarded outright on
failure), never a ``q_best_iterate``, never the mapped PPO seed, never a non-finite result.

For each finite rescue attempt::

    normalized_position    = position_error_m / 0.0001
    normalized_orientation = orientation_error_deg / 0.1
    primary_score           = max(normalized_position, normalized_orientation)
    secondary_score          = normalized_position + normalized_orientation

Ranking key: ``(primary_score, secondary_score, attempt_index)``, smaller is better. No
continuity penalty, joint-jump penalty, previous-action penalty, duplicate-action penalty,
attempt-progress penalty, or baseline score is ever added to this key.
"""

from dataclasses import dataclass

import numpy as np

from srpdik.mpdik_constants import DISTANCE_ERROR_THRESHOLD_M, ORIENTATION_ERROR_THRESHOLD_DEG


@dataclass(frozen=True)
class RescueCandidate:
    """One finite PPO rescue attempt's own final ``result.q_solution`` (V6 spec section 7)."""

    q: np.ndarray
    position_error_m: float
    orientation_error_deg: float
    primary_score: float
    secondary_score: float
    attempt_index: int

    def ranking_key(self):
        return (float(self.primary_score), float(self.secondary_score), int(self.attempt_index))


def build_rescue_candidate(
    q_solution: np.ndarray,
    position_error_m: float,
    orientation_error_deg: float,
    *,
    attempt_index: int,
) -> RescueCandidate:
    normalized_position = float(position_error_m) / DISTANCE_ERROR_THRESHOLD_M
    normalized_orientation = float(orientation_error_deg) / ORIENTATION_ERROR_THRESHOLD_DEG
    return RescueCandidate(
        q=np.asarray(q_solution, dtype=np.float64).copy(),
        position_error_m=float(position_error_m),
        orientation_error_deg=float(orientation_error_deg),
        primary_score=max(normalized_position, normalized_orientation),
        secondary_score=normalized_position + normalized_orientation,
        attempt_index=int(attempt_index),
    )


def candidate_is_better(candidate: RescueCandidate, incumbent: RescueCandidate) -> bool:
    """True iff ``candidate`` ranks strictly better than ``incumbent`` (smaller key wins)."""
    return candidate.ranking_key() < incumbent.ranking_key()
