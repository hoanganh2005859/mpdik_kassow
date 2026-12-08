"""The checkpoint ranking policy for MPDIK V7 (V6 spec section 12).

The order is fixed and total. Criteria are applied in this exact sequence, each one only
breaking ties left by the previous:

    1. complete_trajectory_runs      larger is better
    2. successful_waypoints          larger is better
    3. ppo_rescued_waypoints         larger is better
    4. ppo_unresolved_waypoints      smaller is better
    5. mean_attempt_to_success       smaller is better
    6. overall_position_rmse_mm      smaller is better
    7. overall_orientation_rmse_deg  smaller is better
    8. evaluation_runtime_seconds    smaller is better
    9. timestep                      smaller is better (only if every metric above is tied)

Deliberately NOT part of the ranking: training reward, episode reward, policy loss, value loss,
entropy, "the last checkpoint", "the largest timestep", any seed, and training wall-clock time.
All metrics come from a full deterministic MPDIK evaluation of the checkpoint on Dataset V5 --
never from training statistics.
"""

import math
from typing import Any, Dict, List, Sequence, Tuple

RANKING_POLICY_VERSION = "mpdik-v6-ranking-v1.0.0"

RANKING_CRITERIA: Tuple[Dict[str, str], ...] = (
    {"metric": "complete_trajectory_runs", "direction": "maximize", "rank": "1"},
    {"metric": "successful_waypoints", "direction": "maximize", "rank": "2"},
    {"metric": "ppo_rescued_waypoints", "direction": "maximize", "rank": "3"},
    {"metric": "ppo_unresolved_waypoints", "direction": "minimize", "rank": "4"},
    {"metric": "mean_attempt_to_success", "direction": "minimize", "rank": "5"},
    {"metric": "overall_position_rmse_mm", "direction": "minimize", "rank": "6"},
    {"metric": "overall_orientation_rmse_deg", "direction": "minimize", "rank": "7"},
    {"metric": "evaluation_runtime_seconds", "direction": "minimize", "rank": "8"},
    {"metric": "timestep", "direction": "minimize", "rank": "9 (only if all above are tied)"},
)

EXCLUDED_FROM_RANKING = (
    "training_reward",
    "episode_reward",
    "policy_loss",
    "value_loss",
    "entropy",
    "last_checkpoint",
    "largest_timestep",
    "seed",
    "training_wall_clock_time",
    "rescue_rate",
    "non_finite_attempt_count",
)


def _finite(value: Any, fallback: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return fallback
    return number if math.isfinite(number) else fallback


def ranking_key(metrics: Dict[str, Any]) -> Tuple:
    """The total ordering key. ``sorted(candidates, key=ranking_key)[0]`` is the winner."""
    return (
        -int(metrics.get("complete_trajectory_runs", 0)),
        -int(metrics.get("successful_waypoints", 0)),
        -int(metrics.get("ppo_rescued_waypoints", 0)),
        int(metrics.get("ppo_unresolved_waypoints", 0)),
        _finite(metrics.get("mean_attempt_to_success"), math.inf),
        _finite(metrics.get("overall_position_rmse_mm"), math.inf),
        _finite(metrics.get("overall_orientation_rmse_deg"), math.inf),
        _finite(metrics.get("evaluation_runtime_seconds"), math.inf),
        int(metrics.get("timestep", 0)),
    )


def rank_checkpoints(candidates: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return the candidates ordered best-first under the locked policy."""
    return sorted(list(candidates), key=ranking_key)


def select_best(candidates: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """The single winning candidate. Raises ``ValueError`` if there are none."""
    ranked = rank_checkpoints(candidates)
    if not ranked:
        raise ValueError("no checkpoint candidates to rank")
    return ranked[0]


def decisive_criterion(winner: Dict[str, Any], runner_up: Dict[str, Any]) -> str:
    """Which criterion actually separated the top two candidates."""
    winner_key = ranking_key(winner)
    runner_key = ranking_key(runner_up)
    for index, criterion in enumerate(RANKING_CRITERIA):
        if winner_key[index] != runner_key[index]:
            return criterion["metric"]
    return "identical_metrics"


def ranking_policy() -> Dict[str, Any]:
    """The machine-readable policy description written into every selection manifest."""
    return {
        "ranking_policy_version": RANKING_POLICY_VERSION,
        "primary_objective": "maximize the number of trials completed 200/200 waypoints",
        "criteria_in_order": [dict(c) for c in RANKING_CRITERIA],
        "excluded_from_ranking": list(EXCLUDED_FROM_RANKING),
        "evaluation_mode": "full deterministic MPDIK-V7 evaluation (DLS-first baseline + PPO "
        "rescue on failure) on the resolved Dataset V5 task set",
        "deterministic": True,
        "subset_evaluation_allowed_for_selection": False,
    }
