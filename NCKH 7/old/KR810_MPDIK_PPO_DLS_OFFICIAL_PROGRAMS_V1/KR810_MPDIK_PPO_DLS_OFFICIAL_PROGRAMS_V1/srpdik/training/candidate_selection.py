"""Development lexicographic checkpoint/candidate selection rule (session 3).

Replaces bare mean-reward comparison for two decisions this session makes:

- which ``log_std_init`` sweep candidate to carry into medium training, and
- which curriculum-stage checkpoint of the medium run to call "selected".

The order is fixed and stated once, here, so both callers and every report reference the same
rule instead of restating it:

    1. finite metrics beats non-finite (a run with a NaN/Inf anywhere is disqualified outright)
    2. lower degradation_rate wins
    3. higher standard_success_rate wins
    4. higher rescue_rate wins
    5. lower safety_fallback_rate wins
    6. lower action_saturation_rate wins
    7. an iteration_delta closer to (or below) zero wins -- fewer solver iterations than baseline
       is better than more
    8. mean_reward only breaks a tie after all seven of the above are equal

This is still an **engineering** rule for a development-only bring-up session, not the paired
lexicographic research protocol with bootstrap confidence intervals that the design document
describes -- that requires validation-split evidence this session never touches. Every artifact
that records a selection also records this docstring's rule by name
(:data:`CANDIDATE_SELECTION_RULE`), never bare "selection_score".
"""

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

CANDIDATE_SELECTION_RULE: Tuple[str, ...] = (
    "finite_metrics: non-finite disqualifies",
    "degradation_rate: lower is better",
    "standard_success_rate: higher is better",
    "rescue_rate: higher is better",
    "safety_fallback_rate: lower is better",
    "action_saturation_rate: lower is better",
    "iteration_delta: lower (less-worse than baseline) is better",
    "mean_reward: tie-break only",
)

CANDIDATE_SELECTION_RULE_ID = "dev_lexicographic_v1"


def _finite(value, *, worst: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return worst
    return number if np.isfinite(number) else worst


def candidate_rank_key(summary: dict) -> Tuple[float, ...]:
    """A tuple such that ``max()`` / ``sorted(..., reverse=True)`` implements the rule above.

    Every component is oriented so that a *larger* tuple entry means *better*, including the
    metrics whose raw sense is "lower is better" (negated here once, so callers never have to
    remember which direction each field points).
    """
    finite = bool(summary.get("all_metrics_finite", False))

    degradation = _finite(summary.get("degradation_rate"), worst=float("inf"))
    success = _finite(summary.get("standard_success_rate"), worst=float("-inf"))
    rescue = _finite(summary.get("rescue_rate"), worst=float("-inf"))
    fallback = _finite(summary.get("safety_fallback_rate"), worst=float("inf"))
    saturation = _finite(summary.get("action_saturation_rate"), worst=float("inf"))
    iteration_delta = _finite(
        summary.get("mean_iteration_delta", summary.get("iteration_delta")), worst=float("inf")
    )
    reward = _finite(summary.get("mean_reward"), worst=float("-inf"))

    if not finite:
        # A non-finite run must lose to every finite one regardless of any other field.
        degradation = float("inf")

    return (
        1.0 if finite else 0.0,
        -degradation,
        success,
        rescue,
        -fallback,
        -saturation,
        -iteration_delta,
        reward,
    )


def select_best_candidate(
    candidates: Sequence[Tuple[str, dict]]
) -> Tuple[str, dict, Tuple[float, ...]]:
    """Pick the best ``(candidate_id, summary)`` pair under :func:`candidate_rank_key`.

    Raises ``ValueError`` on an empty sequence rather than returning a meaningless default.
    """
    if not candidates:
        raise ValueError("select_best_candidate requires at least one candidate")
    ranked = sorted(candidates, key=lambda item: candidate_rank_key(item[1]), reverse=True)
    best_id, best_summary = ranked[0]
    return best_id, best_summary, candidate_rank_key(best_summary)


def selection_record(
    candidates: Sequence[Tuple[str, dict]], *, selected_id: str
) -> dict:
    """The full, auditable record of a selection: rule, ranking and every candidate's key."""
    ranking = sorted(
        candidates, key=lambda item: candidate_rank_key(item[1]), reverse=True
    )
    return {
        "rule_id": CANDIDATE_SELECTION_RULE_ID,
        "rule": list(CANDIDATE_SELECTION_RULE),
        "selected_candidate_id": selected_id,
        "ranking": [
            {
                "candidate_id": candidate_id,
                "rank_key": list(candidate_rank_key(summary)),
            }
            for candidate_id, summary in ranking
        ],
        "notes": [
            "development engineering selection rule for bring-up; not the paired lexicographic "
            "research protocol, which requires validation-split bootstrap evidence this session "
            "never touches."
        ],
    }
