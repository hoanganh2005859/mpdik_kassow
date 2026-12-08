"""Recorders: turn the wrapper's step payloads into CSV rows and into evaluation aggregates.

Two implementations of the same tiny protocol (``record_step`` / ``record_episode``):

- :class:`CsvRecorder` writes the training logs to disk.
- :class:`MetricsCollector` accumulates in memory for a deterministic evaluation, where the
  outcome is a small set of aggregate rates rather than a per-step trace.

**Non-finite values are counted, never dropped.** Every collector tracks how many rewards,
actions and observations were non-finite; a run that produced even one is not "clean", and the
smoke gate reads exactly this counter instead of inferring health from an absence of crashes.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from srpdik.training.logging_io import CsvLog


def _component(components: dict, name: str) -> float:
    value = components.get(name)
    return float(value) if value is not None else 0.0


class CsvRecorder:
    """Writes step/safety/action/episode rows into the run's CSV logs."""

    def __init__(self, logs: Dict[str, CsvLog], *, enabled: bool = True) -> None:
        self.logs = logs
        self.enabled = bool(enabled)
        self.steps_recorded = 0
        self.episodes_recorded = 0
        self.non_finite_rewards = 0

    def record_episode(self, row: dict) -> None:
        log = self.logs.get("episode_samples")
        if log is not None:
            log.write(row)
        self.episodes_recorded += 1

    def record_step(self, payload: dict) -> None:
        self.steps_recorded += 1
        if not payload.get("reward_finite", True):
            self.non_finite_rewards += 1
        if not self.enabled:
            return

        labels = payload["labels"]
        base = {
            "global_timestep": labels["global_timestep"],
            "stage_id": labels["stage_id"],
            "episode_index": payload["episode_index"],
            "waypoint_index": payload["waypoint_index"],
            "mode": payload["mode"],
        }

        safety = payload["safety"]
        safety_log = self.logs.get("safety_metrics")
        if safety_log is not None:
            safety_log.write(
                {
                    **base,
                    "accepted": safety.get("accepted"),
                    "fallback_used": safety.get("fallback_used"),
                    "reason": safety.get("reason"),
                    "projection_distance": safety.get("projection_distance"),
                    "seed_displacement": safety.get("seed_displacement"),
                    "base_probe_score": safety.get("base_probe_score"),
                    "proposal_probe_score": safety.get("proposal_probe_score"),
                    "base_margin": safety.get("base_margin"),
                    "proposal_margin": safety.get("proposal_margin"),
                    "base_sigma_min": safety.get("base_sigma_min"),
                    "proposal_sigma_min": safety.get("proposal_sigma_min"),
                }
            )

        action = payload["action"]
        action_log = self.logs.get("action_metrics")
        if action_log is not None:
            action_log.write(
                {
                    **base,
                    "action_norm": action["norm"],
                    "action_max_abs": action["max_abs"],
                    "saturated_joints": action["saturated_joints"],
                    "saturation_rate": action["saturation_rate"],
                    "action_per_joint": action["per_joint"],
                }
            )

        components = payload["components"]
        hybrid = payload["hybrid"]
        baseline = payload["baseline"]
        timing = payload["timing"]
        step_log = self.logs.get("step_metrics")
        if step_log is not None:
            step_log.write(
                {
                    **base,
                    "reward_total": payload["reward_total"],
                    "reward_rescue": _component(components, "rescue"),
                    "reward_degradation": _component(components, "degradation"),
                    "reward_error_improvement": _component(components, "error_improvement"),
                    "reward_iteration_improvement": _component(
                        components, "iteration_improvement"
                    ),
                    "reward_action_penalty": _component(components, "action_penalty"),
                    "reward_limit_penalty": _component(components, "limit_penalty"),
                    "reward_singularity_penalty": _component(components, "singularity_penalty"),
                    "reward_fallback_penalty": _component(components, "fallback_penalty"),
                    "reward_smoothness": _component(components, "smoothness"),
                    "hybrid_standard_success": hybrid.get("standard_success"),
                    "hybrid_strict_success": hybrid.get("success"),
                    "baseline_standard_success": baseline.get("standard_success"),
                    "hybrid_iterations": hybrid.get("iterations"),
                    "baseline_iterations": baseline.get("iterations"),
                    "hybrid_failure_reason": hybrid.get("failure_reason"),
                    "baseline_failure_reason": baseline.get("failure_reason"),
                    "position_error_m": hybrid.get("position_error_m"),
                    "orientation_error_deg": hybrid.get("orientation_error_deg"),
                    "env_step_time_ms": timing["env_step_time_ms"],
                    "dls_solve_time_ms": timing["dls_solve_time_ms"],
                    "env_overhead_time_ms": timing["env_overhead_time_ms"],
                    "policy_inference_time_ms": timing["policy_inference_time_ms"],
                    "terminated": payload["terminated"],
                    "truncated": payload["truncated"],
                }
            )


@dataclass
class MetricsCollector:
    """In-memory aggregate over a set of steps (one evaluation pass, or one training window)."""

    steps: int = 0
    episodes: int = 0
    reward_sum: float = 0.0
    hybrid_standard_success: int = 0
    hybrid_strict_success: int = 0
    baseline_standard_success: int = 0
    rescue: int = 0
    degradation: int = 0
    hybrid_iterations: List[float] = field(default_factory=list)
    baseline_iterations: List[float] = field(default_factory=list)
    safety_accepted: int = 0
    safety_fallback: int = 0
    saturation_rates: List[float] = field(default_factory=list)
    action_norms: List[float] = field(default_factory=list)
    position_errors: List[float] = field(default_factory=list)
    orientation_errors_deg: List[float] = field(default_factory=list)
    failure_reasons: Dict[str, int] = field(default_factory=dict)
    safety_reasons: Dict[str, int] = field(default_factory=dict)
    mode_counts: Dict[str, int] = field(default_factory=dict)
    non_finite_rewards: int = 0
    non_finite_actions: int = 0
    episode_rewards: List[float] = field(default_factory=list)
    _current_episode_reward: float = 0.0
    plans: List[dict] = field(default_factory=list)

    # ---- recorder protocol ------------------------------------------------------------

    def record_episode(self, row: dict) -> None:
        self.episodes += 1
        self.plans.append(dict(row))
        self._current_episode_reward = 0.0

    def record_step(self, payload: dict) -> None:
        self.steps += 1
        reward = float(payload["reward_total"])
        if payload.get("reward_finite", True) and np.isfinite(reward):
            self.reward_sum += reward
            self._current_episode_reward += reward
        else:
            self.non_finite_rewards += 1
        if not payload.get("finite_action", True):
            self.non_finite_actions += 1

        mode = payload.get("mode") or "unknown"
        self.mode_counts[mode] = self.mode_counts.get(mode, 0) + 1

        hybrid = payload["hybrid"]
        baseline = payload["baseline"]
        hybrid_standard = bool(hybrid.get("standard_success", False))
        baseline_standard = bool(baseline.get("standard_success", False))
        self.hybrid_standard_success += int(hybrid_standard)
        self.hybrid_strict_success += int(bool(hybrid.get("success", False)))
        self.baseline_standard_success += int(baseline_standard)
        self.rescue += int((not baseline_standard) and hybrid_standard)
        self.degradation += int(baseline_standard and (not hybrid_standard))

        for values, source, key in (
            (self.hybrid_iterations, hybrid, "iterations"),
            (self.baseline_iterations, baseline, "iterations"),
        ):
            value = source.get(key)
            if value is not None and np.isfinite(float(value)):
                values.append(float(value))

        for values, key in (
            (self.position_errors, "position_error_m"),
            (self.orientation_errors_deg, "orientation_error_deg"),
        ):
            value = hybrid.get(key)
            if value is not None and np.isfinite(float(value)):
                values.append(float(value))

        reason = hybrid.get("failure_reason")
        if reason:
            self.failure_reasons[reason] = self.failure_reasons.get(reason, 0) + 1

        safety = payload["safety"]
        accepted = bool(safety.get("accepted", False))
        self.safety_accepted += int(accepted)
        self.safety_fallback += int(bool(safety.get("fallback_used", False)))
        safety_reason = safety.get("reason") or "unknown"
        self.safety_reasons[safety_reason] = self.safety_reasons.get(safety_reason, 0) + 1

        action = payload["action"]
        self.saturation_rates.append(float(action["saturation_rate"]))
        norm = float(action["norm"])
        if np.isfinite(norm):
            self.action_norms.append(norm)

        if payload["terminated"] or payload["truncated"]:
            self.episode_rewards.append(self._current_episode_reward)
            self._current_episode_reward = 0.0

    # ---- aggregation ---------------------------------------------------------------------

    def _rate(self, count: int) -> float:
        return float(count) / float(self.steps) if self.steps else 0.0

    @staticmethod
    def _mean(values: List[float]) -> float:
        return float(np.mean(values)) if values else float("nan")

    def summary(self) -> dict:
        """Aggregate rates. ``all_metrics_finite`` is the smoke/gate health signal."""
        metrics = {
            "num_episodes": self.episodes,
            "num_steps": self.steps,
            "mean_reward": self.reward_sum / self.steps if self.steps else float("nan"),
            "mean_episode_reward": self._mean(self.episode_rewards),
            "standard_success_rate": self._rate(self.hybrid_standard_success),
            "strict_success_rate": self._rate(self.hybrid_strict_success),
            "baseline_standard_success_rate": self._rate(self.baseline_standard_success),
            "rescue_rate": self._rate(self.rescue),
            "degradation_rate": self._rate(self.degradation),
            "mean_dls_iterations": self._mean(self.hybrid_iterations),
            "mean_baseline_dls_iterations": self._mean(self.baseline_iterations),
            "safety_accept_rate": self._rate(self.safety_accepted),
            "safety_fallback_rate": self._rate(self.safety_fallback),
            "action_saturation_rate": self._mean(self.saturation_rates),
            "mean_action_norm": self._mean(self.action_norms),
            "mean_position_error_m": self._mean(self.position_errors),
            "mean_orientation_error_deg": self._mean(self.orientation_errors_deg),
            "non_finite_rewards": self.non_finite_rewards,
            "non_finite_actions": self.non_finite_actions,
        }
        finite_checked = [
            metrics[key]
            for key in (
                "mean_reward",
                "standard_success_rate",
                "degradation_rate",
                "rescue_rate",
                "safety_fallback_rate",
                "action_saturation_rate",
            )
        ]
        metrics["all_metrics_finite"] = bool(
            self.steps > 0
            and self.non_finite_rewards == 0
            and self.non_finite_actions == 0
            and all(np.isfinite(value) for value in finite_checked)
        )
        metrics["failure_reasons"] = dict(self.failure_reasons)
        metrics["safety_reasons"] = dict(self.safety_reasons)
        metrics["mode_counts"] = dict(self.mode_counts)
        return metrics


def selection_score(summary: dict) -> float:
    """Engineering checkpoint-selection score for the smoke phase -- **not** a research rule.

    Lexicographic paired ranking (design section 15) is the real protocol and is not implemented
    yet. Until it is, "best" here means: do no harm first (degradation dominates), then rescue,
    then standard success, then a small tie-break on mean reward. Mean episode reward alone is
    explicitly *not* the criterion, because a policy can raise it by riding the safety fallback.
    """
    if not summary.get("all_metrics_finite", False):
        return float("-inf")
    degradation = float(summary.get("degradation_rate", 1.0))
    rescue = float(summary.get("rescue_rate", 0.0))
    success = float(summary.get("standard_success_rate", 0.0))
    mean_reward = float(summary.get("mean_reward", 0.0))
    if not np.isfinite(mean_reward):
        return float("-inf")
    return (
        -100.0 * degradation
        + 10.0 * rescue
        + 1.0 * success
        + 0.01 * float(np.clip(mean_reward, -10.0, 10.0))
    )
