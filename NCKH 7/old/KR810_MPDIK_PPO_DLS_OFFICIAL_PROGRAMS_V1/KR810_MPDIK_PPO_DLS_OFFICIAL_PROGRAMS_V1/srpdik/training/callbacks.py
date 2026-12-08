"""SB3 callbacks: clock, logging, checkpointing, evaluation and the non-finite guard.

All of them key their intervals off the **stage-local** timestep, matching the curriculum's
progression rule. A callback that fired on the global counter would checkpoint and evaluate on a
schedule that drifts relative to whichever stage is actually running.

Callback responsibilities, one each:

- :class:`RunClockCallback` -- keeps the run clock (and the curriculum's counters) in step with
  the model, so every log row is labeled with the timestep and stage it belongs to.
- :class:`NonFiniteGuardCallback` -- aborts on the first non-finite reward, action or loss.
  Nothing downstream is allowed to average a NaN away.
- :class:`TrainingMetricsCallback` -- writes the PPO optimizer diagnostics.
- :class:`CheckpointCallback` -- periodic checkpoints, each with its full manifest.
- :class:`EvaluationCallback` -- periodic deterministic development evaluation and best-model
  selection.

``_on_step`` returning ``False`` stops ``learn`` cleanly; the guard uses it rather than raising
inside SB3's rollout loop so the caller can still save diagnostics before exiting.
"""

import time
from pathlib import Path
from typing import List, Optional

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from srpdik.training.checkpoint import prune_checkpoints, save_checkpoint
from srpdik.training.metrics import selection_score
from srpdik.training.run_state import PHASE_TRAIN, package_versions


class RunClockCallback(BaseCallback):
    """Publishes the current timestep/stage onto the run clock and the curriculum state."""

    def __init__(self, clock, curriculum, *, stage_start_timestep: int, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.clock = clock
        self.curriculum = curriculum
        self.stage_start_timestep = int(stage_start_timestep)
        self.stage_local_offset = int(curriculum.state.stage_local_timestep)

    def _on_training_start(self) -> None:
        self.clock.stage_id = self.curriculum.state.stage_id
        self.clock.phase = PHASE_TRAIN
        self._publish()

    def _publish(self) -> None:
        stage_local = self.stage_local_offset + (
            int(self.model.num_timesteps) - self.stage_start_timestep
        )
        self.clock.global_timestep = int(self.model.num_timesteps)
        self.clock.stage_local_timestep = stage_local
        self.curriculum.state.stage_local_timestep = stage_local
        self.curriculum.set_global_timestep(int(self.model.num_timesteps))

    def _on_step(self) -> bool:
        self._publish()
        return True


class NonFiniteGuardCallback(BaseCallback):
    """Stops training on the first non-finite reward, action or optimizer statistic."""

    def __init__(self, *, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.violations: List[str] = []

    def _record(self, message: str) -> None:
        self.violations.append(message)

    def _on_step(self) -> bool:
        rewards = self.locals.get("rewards")
        if rewards is not None and not np.all(np.isfinite(np.asarray(rewards, dtype=np.float64))):
            self._record(f"non-finite reward at timestep {self.model.num_timesteps}: {rewards}")
            return False

        actions = self.locals.get("actions")
        if actions is not None and not np.all(np.isfinite(np.asarray(actions, dtype=np.float64))):
            self._record(f"non-finite action at timestep {self.model.num_timesteps}")
            return False
        return True

    def _on_rollout_start(self) -> None:
        self._check_losses()

    def _on_training_end(self) -> None:
        self._check_losses()

    def _check_losses(self) -> None:
        values = getattr(self.model.logger, "name_to_value", {})
        for key in (
            "train/policy_gradient_loss",
            "train/value_loss",
            "train/entropy_loss",
            "train/loss",
            "train/approx_kl",
        ):
            if key in values and not np.isfinite(float(values[key])):
                self._record(f"non-finite {key} at timestep {self.model.num_timesteps}")


class TrainingMetricsCallback(BaseCallback):
    """Writes one ``training_metrics.csv`` row per PPO update.

    SB3 populates ``logger.name_to_value`` inside ``train()``, which runs *after* a rollout ends
    and *before* the next one starts -- so the values are read at ``_on_rollout_start`` (and once
    more at training end for the final update), not at ``_on_rollout_end``, where they would
    still be from the previous iteration.
    """

    def __init__(self, log, clock, *, started_at: Optional[float] = None, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.log = log
        self.clock = clock
        self.started_at = started_at if started_at is not None else time.perf_counter()
        self.rows_written = 0
        self._last_n_updates = -1

    def _value(self, key: str):
        values = getattr(self.model.logger, "name_to_value", {})
        if key not in values:
            return None
        value = float(values[key])
        return value if np.isfinite(value) else float("nan")

    def _grad_norm(self) -> Optional[float]:
        """Global L2 gradient norm over the policy parameters, if gradients are still attached."""
        total = 0.0
        found = False
        for parameter in self.model.policy.parameters():
            if parameter.grad is not None:
                found = True
                total += float(parameter.grad.detach().norm(2).item()) ** 2
        return float(np.sqrt(total)) if found else None

    def _write(self) -> None:
        n_updates = int(getattr(self.model, "_n_updates", 0))
        if n_updates == self._last_n_updates:
            return
        self._last_n_updates = n_updates

        elapsed = time.perf_counter() - self.started_at
        self.log.write(
            {
                "global_timestep": int(self.model.num_timesteps),
                "stage_id": self.clock.stage_id,
                "stage_local_timestep": self.clock.stage_local_timestep,
                "iteration": n_updates,
                "learning_rate": self._value("train/learning_rate"),
                "policy_gradient_loss": self._value("train/policy_gradient_loss"),
                "value_loss": self._value("train/value_loss"),
                "entropy_loss": self._value("train/entropy_loss"),
                "total_loss": self._value("train/loss"),
                "approx_kl": self._value("train/approx_kl"),
                "clip_fraction": self._value("train/clip_fraction"),
                "explained_variance": self._value("train/explained_variance"),
                "grad_norm": self._grad_norm(),
                "std": self._value("train/std"),
                "n_updates": n_updates,
                "fps": (
                    float(self.model.num_timesteps) / elapsed if elapsed > 0 else float("nan")
                ),
                "elapsed_s": elapsed,
            }
        )
        self.rows_written += 1

    def _on_rollout_start(self) -> None:
        if int(getattr(self.model, "_n_updates", 0)) > 0:
            self._write()

    def _on_training_end(self) -> None:
        if int(getattr(self.model, "_n_updates", 0)) > 0:
            self._write()

    def _on_step(self) -> bool:
        return True


class CheckpointCallback(BaseCallback):
    """Periodic checkpoint on the stage-local clock, each with a full manifest."""

    def __init__(
        self,
        *,
        directories,
        clock,
        curriculum,
        normalizer,
        training_config,
        dataset_fingerprint: str,
        dataset_version: str,
        interval_steps: int,
        keep_last: int = 5,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose)
        self.directories = directories
        self.clock = clock
        self.curriculum = curriculum
        self.normalizer = normalizer
        self.training_config = training_config
        self.dataset_fingerprint = dataset_fingerprint
        self.dataset_version = dataset_version
        self.interval_steps = int(interval_steps)
        self.keep_last = int(keep_last)
        self.saved_paths: List[Path] = []
        self._next_at = None

    def _on_training_start(self) -> None:
        if self._next_at is None:
            local = self.curriculum.state.stage_local_timestep
            self._next_at = ((local // self.interval_steps) + 1) * self.interval_steps

    def save_now(self, *, kind: str = "checkpoint") -> Path:
        steps = int(self.model.num_timesteps)
        model_path = self.directories.checkpoint_path(steps)
        save_checkpoint(
            self.model,
            model_path=model_path,
            manifest_path=self.directories.checkpoint_manifest_path(steps),
            normalizer=self.normalizer,
            normalization_dir=self.directories.normalization,
            training_config=self.training_config,
            curriculum_state=self.curriculum.state,
            dataset_fingerprint=self.dataset_fingerprint,
            dataset_version=self.dataset_version,
            kind=kind,
            packages=package_versions(),
        )
        self.curriculum.save(self.directories.curriculum_state_path)
        if model_path not in self.saved_paths:
            self.saved_paths.append(model_path)

        # ``best_model.zip`` and ``final_model.zip`` live under different names and are never
        # candidates for pruning; only the periodic ``checkpoint_<steps>.zip`` series rotates.
        if self.keep_last > 0:
            removed = prune_checkpoints(self.directories.existing_checkpoints(), self.keep_last)
            self.saved_paths = [p for p in self.saved_paths if p not in removed]
        return model_path

    def _on_step(self) -> bool:
        if self._next_at is not None and self.clock.stage_local_timestep >= self._next_at:
            self.save_now()
            self._next_at += self.interval_steps
        return True


class EvaluationCallback(BaseCallback):
    """Deterministic development evaluation on the stage-local clock, plus best-model selection.

    "Best" is :func:`srpdik.training.metrics.selection_score` -- an engineering rule that puts
    do-no-harm ahead of rescue ahead of success, with mean reward only as a tie-break. It is not
    the paired lexicographic research protocol, and the evaluation row records the score it used
    so no later reader has to guess.
    """

    def __init__(
        self,
        *,
        evaluator,
        log,
        clock,
        curriculum,
        directories,
        normalizer,
        training_config,
        dataset_fingerprint: str,
        dataset_version: str,
        interval_steps: int,
        started_at: Optional[float] = None,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose)
        self.evaluator = evaluator
        self.log = log
        self.clock = clock
        self.curriculum = curriculum
        self.directories = directories
        self.normalizer = normalizer
        self.training_config = training_config
        self.dataset_fingerprint = dataset_fingerprint
        self.dataset_version = dataset_version
        self.interval_steps = int(interval_steps)
        self.started_at = started_at if started_at is not None else time.perf_counter()

        self.best_score = float("-inf")
        self.best_summary: Optional[dict] = None
        self.last_summary: Optional[dict] = None
        self.evaluations = 0
        self._next_at = None

    def _on_training_start(self) -> None:
        if self._next_at is None:
            local = self.curriculum.state.stage_local_timestep
            self._next_at = ((local // self.interval_steps) + 1) * self.interval_steps

    def evaluate_now(self) -> dict:
        summary = self.evaluator.run(self.model)
        self.evaluations += 1
        self.last_summary = summary
        self.curriculum.record_evaluation(summary)

        score = selection_score(summary)
        is_best = score > self.best_score
        if is_best:
            self.best_score = score
            self.best_summary = dict(summary)
            save_checkpoint(
                self.model,
                model_path=self.directories.best_model_path,
                manifest_path=self.directories.best_model_path.with_suffix(".manifest.json"),
                normalizer=self.normalizer,
                normalization_dir=self.directories.normalization,
                training_config=self.training_config,
                curriculum_state=self.curriculum.state,
                dataset_fingerprint=self.dataset_fingerprint,
                dataset_version=self.dataset_version,
                kind="best",
                packages=package_versions(),
                notes=[
                    "selected by srpdik.training.metrics.selection_score (engineering rule, "
                    "not the paired lexicographic research protocol)"
                ],
            )

        self.log.write(
            {
                "global_timestep": int(self.model.num_timesteps),
                "stage_id": self.clock.stage_id,
                "stage_local_timestep": self.clock.stage_local_timestep,
                "num_episodes": summary["num_episodes"],
                "num_steps": summary["num_steps"],
                "mean_reward": summary["mean_reward"],
                "mean_episode_reward": summary["mean_episode_reward"],
                "standard_success_rate": summary["standard_success_rate"],
                "strict_success_rate": summary["strict_success_rate"],
                "baseline_standard_success_rate": summary["baseline_standard_success_rate"],
                "rescue_rate": summary["rescue_rate"],
                "degradation_rate": summary["degradation_rate"],
                "mean_dls_iterations": summary["mean_dls_iterations"],
                "mean_baseline_dls_iterations": summary["mean_baseline_dls_iterations"],
                "safety_accept_rate": summary["safety_accept_rate"],
                "safety_fallback_rate": summary["safety_fallback_rate"],
                "action_saturation_rate": summary["action_saturation_rate"],
                "mean_action_norm": summary["mean_action_norm"],
                "mean_position_error_m": summary["mean_position_error_m"],
                "mean_orientation_error_deg": summary["mean_orientation_error_deg"],
                "all_metrics_finite": summary["all_metrics_finite"],
                "is_best": is_best,
                "selection_score": score,
                "elapsed_s": time.perf_counter() - self.started_at,
            }
        )
        return summary

    def _on_step(self) -> bool:
        if self._next_at is not None and self.clock.stage_local_timestep >= self._next_at:
            self.evaluate_now()
            self._next_at += self.interval_steps
        return True
