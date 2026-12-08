"""Smoke-only subset guard (V6 prompt section 4.3).

``--trials`` / ``--waypoints`` / ``--max-trials`` / ``--max-waypoints`` (or any equivalent subset
selector) are smoke-only: they exist to make the pipeline fast to exercise, never to produce an
official model ranking. Every entry point that accepts a subset selector must call
:func:`assert_subset_requires_smoke` before doing any work, and every evaluation/selection output
must be labeled with :func:`evaluation_scope_fields` so a smoke result can never be mistaken for an
official one downstream.

A smoke run (``smoke=True``) is *also* always treated as non-official even when no subset selector
was actually passed (e.g. ``train_mpdik.py --smoke`` only shrinks the timestep budget, never a
trial/waypoint subset) -- ``--smoke`` itself means "pipeline check, not a research result".
"""

from typing import Any, Dict, Optional, Sequence

SUBSET_SMOKE_ONLY_MESSAGE = (
    "Subset evaluation is smoke-only and cannot produce an official model ranking."
)


def is_subset_requested(
    trials: Optional[Sequence[int]] = None,
    waypoints: Optional[Sequence[int]] = None,
    *,
    max_trials: Optional[int] = None,
    max_waypoints: Optional[int] = None,
) -> bool:
    """True if any subset selector (trials/waypoints/max-trials/max-waypoints) was passed."""
    return (
        trials is not None
        or waypoints is not None
        or max_trials is not None
        or max_waypoints is not None
    )


def assert_subset_requires_smoke(
    trials: Optional[Sequence[int]] = None,
    waypoints: Optional[Sequence[int]] = None,
    *,
    smoke: bool,
    max_trials: Optional[int] = None,
    max_waypoints: Optional[int] = None,
) -> None:
    """Hard guard (V6 prompt section 4.3): raise unless a subset selector is paired with ``--smoke``.

    Every entry point that exposes a subset selector must call this before doing any work --
    evaluation, checkpoint selection, and artifact packaging alike.
    """
    subset_requested = is_subset_requested(
        trials, waypoints, max_trials=max_trials, max_waypoints=max_waypoints
    )
    if subset_requested and not smoke:
        raise RuntimeError(SUBSET_SMOKE_ONLY_MESSAGE)


def is_official_scope(
    trials: Optional[Sequence[int]] = None,
    waypoints: Optional[Sequence[int]] = None,
    *,
    smoke: bool,
    max_trials: Optional[int] = None,
    max_waypoints: Optional[int] = None,
) -> bool:
    """True only for a full-dataset, non-smoke run -- the only kind eligible for best-model
    selection (V6 prompt sections 4.3, 9.1, 9.3)."""
    if smoke:
        return False
    return not is_subset_requested(trials, waypoints, max_trials=max_trials, max_waypoints=max_waypoints)


def evaluation_scope_fields(
    trials: Optional[Sequence[int]] = None,
    waypoints: Optional[Sequence[int]] = None,
    *,
    smoke: bool,
    max_trials: Optional[int] = None,
    max_waypoints: Optional[int] = None,
) -> Dict[str, Any]:
    """The three labeling fields every evaluation/selection output must carry (V6 prompt section 4.3)."""
    official = is_official_scope(
        trials, waypoints, smoke=smoke, max_trials=max_trials, max_waypoints=max_waypoints
    )
    return {
        "evaluation_scope": "full_dataset" if official else "smoke_subset",
        "official_result": bool(official),
        "eligible_for_best_model_selection": bool(official),
    }
