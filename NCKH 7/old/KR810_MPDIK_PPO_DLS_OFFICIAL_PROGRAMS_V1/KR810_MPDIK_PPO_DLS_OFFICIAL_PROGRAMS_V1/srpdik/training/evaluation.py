"""Deterministic development evaluation used during training.

Three properties make an evaluation comparable across checkpoints, and all three are enforced
here rather than left to the caller:

1. **A fixed episode set.** The plans are generated once, from the evaluation seed, and replayed
   verbatim at every evaluation. Two checkpoints are therefore scored on identical tasks -- not
   on two independent draws from the same distribution.
2. **Frozen statistics.** The evaluation shares the training normalizer (so it sees the
   statistics the policy was actually trained under) but enters it through
   ``ObservationNormalizer.frozen()``, so not one evaluation observation is folded into the
   running statistics. Evaluating must not change what training normalizes by.
3. **Deterministic actions.** ``predict(deterministic=True)`` takes the distribution mean.

Scope: **development split only.** Validation is not opened here at all, and ``frozen_test`` is
refused by the split guard several layers below. Checkpoint selection during a smoke run
therefore uses development evidence, which is exactly what it is for -- it is an engineering
signal, not a research result.
"""

import time
from pathlib import Path
from typing import List, Optional, Union

import numpy as np

from srpdik.config import EnvConfig
from srpdik.data.dataset_v2 import DatasetV2
from srpdik.training.config import TrainingConfig
from srpdik.training.env_factory import build_sampler, build_single_env
from srpdik.training.metrics import MetricsCollector
from srpdik.training.normalization import ObservationNormalizer
from srpdik.training.ppo_factory import predict_action
from srpdik.training.run_state import PHASE_EVAL, PHASE_TRAIN, RunClock
from srpdik.training.sampler import EpisodePlan


class DevelopmentEvaluator:
    """Runs a fixed set of development episodes deterministically against a policy."""

    def __init__(
        self,
        dataset_root: Union[str, Path],
        env_config: EnvConfig,
        config: TrainingConfig,
        dataset: DatasetV2,
        *,
        normalizer: Optional[ObservationNormalizer] = None,
        clock: Optional[RunClock] = None,
        model_context=None,
    ) -> None:
        self.config = config
        self.normalizer = normalizer
        self.clock = clock if clock is not None else RunClock()

        evaluation = config.evaluation
        self.sampler = build_sampler(
            dataset,
            config,
            seed=evaluation.seed,
            stage_id="evaluation",
            horizon=evaluation.horizon,
            initialization_episode_fraction=evaluation.initialization_episode_fraction,
            namespace="srpdik.training.evaluation",
        )
        # Generated once and reused: the point of a fixed set is that it never moves.
        self.plans: List[EpisodePlan] = self.sampler.plans(evaluation.num_episodes)

        self.env = build_single_env(
            dataset_root,
            env_config,
            self.sampler,
            normalizer=normalizer,
            clock=self.clock,
            recorder=None,
            model_context=model_context,
        )
        self._sampling_wrapper = self.env.env  # NormalizingWrapper -> SamplingWrapper
        self._sampling_wrapper.use_plans(self.plans)

    @property
    def num_episodes(self) -> int:
        return len(self.plans)

    def episode_summary(self) -> dict:
        """Composition of the fixed evaluation set, for the run manifest."""
        counts = self.sampler.mode_counts(self.plans)
        difficulties: dict = {}
        for plan in self.plans:
            difficulties[plan.difficulty] = difficulties.get(plan.difficulty, 0) + 1
        return {
            "num_episodes": len(self.plans),
            "horizon": self.config.evaluation.horizon,
            "seed": self.config.evaluation.seed,
            "by_mode": counts,
            "by_difficulty": difficulties,
            "trial_ids": [plan.trial_id for plan in self.plans],
        }

    def run(self, model, *, deterministic: Optional[bool] = None) -> dict:
        """Evaluate ``model`` over the fixed episode set. Returns the aggregate summary."""
        deterministic = (
            self.config.evaluation.deterministic if deterministic is None else bool(deterministic)
        )
        collector = MetricsCollector()
        self._sampling_wrapper.recorder = collector
        self.env.recorder = collector
        self._sampling_wrapper.use_plans(self.plans)

        previous_phase = self.clock.phase
        self.clock.phase = PHASE_EVAL
        started = time.perf_counter()

        # A no-op context manager when normalization is disabled keeps one code path.
        context = self.normalizer.frozen() if self.normalizer is not None else _NullContext()
        try:
            with context:
                for _ in self.plans:
                    observation, _ = self.env.reset()
                    terminated = truncated = False
                    while not (terminated or truncated):
                        inference_started = time.perf_counter()
                        action = predict_action(
                            model, observation, deterministic=deterministic
                        )
                        self.clock.policy_inference_time_ms = (
                            time.perf_counter() - inference_started
                        ) * 1000.0
                        observation, _, terminated, truncated, _ = self.env.step(action)
        finally:
            self.clock.phase = previous_phase
            self._sampling_wrapper.recorder = None
            self.env.recorder = None

        summary = collector.summary()
        summary["elapsed_s"] = time.perf_counter() - started
        summary["deterministic"] = deterministic
        summary["split"] = self.config.split
        return summary

    def assert_deterministic(self, model, *, tolerance: float = 0.0) -> bool:
        """Run the set twice and confirm the aggregate metrics are identical.

        Used by the tests and the training preflight: a deterministic evaluation that is not
        actually reproducible would make every checkpoint comparison meaningless.
        """
        first = self.run(model, deterministic=True)
        second = self.run(model, deterministic=True)
        for key in (
            "mean_reward",
            "standard_success_rate",
            "degradation_rate",
            "rescue_rate",
            "safety_fallback_rate",
            "mean_dls_iterations",
        ):
            a, b = float(first[key]), float(second[key])
            if np.isnan(a) and np.isnan(b):
                continue
            if abs(a - b) > tolerance:
                return False
        return True

    def close(self) -> None:
        self.env.close()


class _NullContext:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False
