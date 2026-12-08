"""The training orchestrator: assemble, run the curriculum, checkpoint, report.

One ``Trainer`` owns one run directory. It is the only place that knows the order of operations,
and it keeps that order explicit rather than spreading it across callbacks:

    resolve config (+ CLI overrides)  ->  guard the output directory
    ->  load the env config and re-assert the locked action-scale invariant
    ->  open the development dataset (fingerprint + version become part of every artifact)
    ->  build or restore the normalizer  ->  build or restore the curriculum
    ->  build the vec env and the PPO model (or load one, after proving it is resumable)
    ->  write resolved_config / run_manifest / seed_manifest / package versions / source state
    ->  for each stage: train to the stage-local budget, evaluate, apply the gate, advance
    ->  final evaluation, final model, final manifests

**Nothing in this file mocks or shortcuts the environment.** A step here is the same step the
Phase-1 tests exercise: 62-D observation, 7-D residual action, residual mapping, safety filter,
one full locked DLS solve. A "smoke" run is small, not fake -- the only thing a smoke config
changes is how many of those real steps are taken.
"""

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np

from srpdik.config import EnvConfig, load_env_config
from srpdik.data.dataset_v2 import DatasetV2
from srpdik.exceptions import CheckpointError, TrainingError
from srpdik.kinematics.model_loader import load_model_context
from srpdik.training.callbacks import (
    CheckpointCallback,
    EvaluationCallback,
    NonFiniteGuardCallback,
    RunClockCallback,
    TrainingMetricsCallback,
)
from srpdik.training.checkpoint import (
    CheckpointManifest,
    assert_resumable,
    save_checkpoint,
)
from srpdik.training.config import TrainingConfig, assert_action_scales_consistent
from srpdik.training.curriculum import Curriculum
from srpdik.training.env_factory import build_dataset, build_vec_env
from srpdik.training.evaluation import DevelopmentEvaluator
from srpdik.training.logging_io import open_training_logs
from srpdik.training.metrics import CsvRecorder, selection_score
from srpdik.training.normalization import ObservationNormalizer
from srpdik.training.ppo_factory import (
    create_ppo,
    describe_policy,
    instrument_policy_inference,
    load_ppo,
)
from srpdik.training.run_state import (
    RunClock,
    RunDirectories,
    package_versions,
    seed_manifest,
    source_state,
    write_package_versions,
    write_run_manifest,
)
from srpdik.utils.json_io import dump_json


@dataclass
class TrainingResult:
    """What a finished (or stopped) run produced."""

    ok: bool
    output_dir: Path
    total_timesteps: int
    elapsed_s: float
    steps_per_second: float
    final_model_path: Optional[Path] = None
    best_model_path: Optional[Path] = None
    normalization_dir: Optional[Path] = None
    final_evaluation: Optional[dict] = None
    curriculum_summary: dict = field(default_factory=dict)
    stages_run: List[dict] = field(default_factory=list)
    violations: List[str] = field(default_factory=list)
    policy_summary: dict = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "output_dir": str(self.output_dir),
            "total_timesteps": self.total_timesteps,
            "elapsed_s": self.elapsed_s,
            "steps_per_second": self.steps_per_second,
            "final_model_path": str(self.final_model_path) if self.final_model_path else None,
            "best_model_path": str(self.best_model_path) if self.best_model_path else None,
            "normalization_dir": (
                str(self.normalization_dir) if self.normalization_dir else None
            ),
            "final_evaluation": self.final_evaluation,
            "curriculum": self.curriculum_summary,
            "stages_run": self.stages_run,
            "violations": list(self.violations),
            "policy": self.policy_summary,
            "notes": list(self.notes),
        }


class Trainer:
    """Owns one training run and its output directory."""

    def __init__(
        self,
        dataset_root: Union[str, Path],
        config: TrainingConfig,
        output_dir: Union[str, Path],
        *,
        command: Optional[List[str]] = None,
        resume: bool = False,
        resume_from: Optional[Union[str, Path]] = None,
        overwrite: bool = False,
        verbose: int = 0,
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.config = config
        self.command = list(command or [])
        self.resume = bool(resume or resume_from is not None)
        self.resume_from = Path(resume_from) if resume_from else None
        self.overwrite = bool(overwrite)
        self.verbose = int(verbose)

        self.directories = RunDirectories.create(output_dir)
        self.clock = RunClock()

        self.env_config: Optional[EnvConfig] = None
        self.dataset: Optional[DatasetV2] = None
        self.normalizer: Optional[ObservationNormalizer] = None
        self.curriculum: Optional[Curriculum] = None
        self.evaluator: Optional[DevelopmentEvaluator] = None
        self.model = None
        self.vec_env = None
        self.samplers: List = []
        self.logs: Dict = {}
        self.recorder: Optional[CsvRecorder] = None
        self._resume_manifest: Optional[CheckpointManifest] = None
        self._prepared = False

    # ---- assembly -----------------------------------------------------------------

    def _guard_output_dir(self) -> None:
        """Never write over another run's artifacts without being told to."""
        if self.resume or self.overwrite:
            return
        if self.directories.is_occupied():
            raise TrainingError(
                f"output directory already contains run artifacts: {self.directories.root}. "
                "Pass --resume to continue that run, or --overwrite to replace it."
            )

    @staticmethod
    def _manifest_path_for(model_path: Path) -> Path:
        return model_path.with_suffix("").with_suffix(".manifest.json")

    def _newest_checkpoint_among(self, directories: RunDirectories) -> Optional[Path]:
        """The candidate with the highest recorded ``global_timestep``, not glob/name order.

        A periodic ``checkpoint_<steps>.zip`` and ``final_model.zip`` share one normalization
        directory, so whichever was written *last* holds the live normalization statistics --
        and that is not always the periodic checkpoint with the highest step count in its
        filename. ``Trainer.run`` always writes a ``final`` checkpoint at the end of every
        invocation (even one stopped by budget, not by curriculum completion), and that save can
        land after the last periodic checkpoint mid-rollout. Picking by filename order would then
        resume from a checkpoint whose manifest hash no longer matches the live normalization
        file. Comparing every candidate's own ``global_timestep`` picks the actually-newest valid
        state regardless of which file happened to be written most recently.
        """
        candidates: List[Path] = list(directories.existing_checkpoints())
        for extra in (directories.final_model_path, directories.best_model_path):
            if extra.is_file():
                candidates.append(extra)
        if not candidates:
            return None

        def _global_timestep(path: Path) -> int:
            manifest_path = self._manifest_path_for(path)
            if not manifest_path.is_file():
                return -1
            try:
                return int(CheckpointManifest.load(manifest_path).global_timestep)
            except CheckpointError:
                return -1

        return max(candidates, key=_global_timestep)

    def _resume_checkpoint_path(self) -> Path:
        if self.resume_from is not None:
            path = self.resume_from
            if path.is_dir():
                directories = RunDirectories.create(path)
                latest = self._newest_checkpoint_among(directories)
                if latest is None or not Path(latest).is_file():
                    raise CheckpointError(f"no checkpoint found under {path}")
                return Path(latest)
            if not path.is_file():
                raise CheckpointError(f"checkpoint not found: {path}")
            return path

        latest = self._newest_checkpoint_among(self.directories)
        if latest is not None:
            return latest
        raise CheckpointError(
            f"--resume was requested but {self.directories.models} holds no checkpoint"
        )

    def prepare(self) -> None:
        """Build every component. Idempotent; safe to call before ``run``."""
        if self._prepared:
            return
        self._guard_output_dir()

        self.env_config = load_env_config(self.config.env_config_name)
        assert_action_scales_consistent(self.env_config.action)

        self.dataset = build_dataset(self.dataset_root, self.config.split)
        dataset_fingerprint = self.dataset.manifest_fingerprint()
        dataset_version = self.dataset.version

        self.logs = open_training_logs(
            self.directories.logs, step_records=self.config.log_step_records
        )
        self.recorder = CsvRecorder(self.logs, enabled=self.config.log_step_records)

        # ---- normalization ----------------------------------------------------------
        if self.config.normalization.enabled:
            if self.resume:
                self.normalizer = ObservationNormalizer.load(
                    self.directories.normalization,
                    expected_dataset_fingerprint=dataset_fingerprint,
                    training=True,
                )
            else:
                self.normalizer = ObservationNormalizer(
                    clip_range=self.config.normalization.clip_range,
                    epsilon=self.config.normalization.epsilon,
                    exclude_indices=self.config.normalization.exclude_indices,
                    fit_split=self.config.split,
                    dataset_fingerprint=dataset_fingerprint,
                    dataset_version=dataset_version,
                    training=True,
                )
        else:
            self.normalizer = None

        # ---- curriculum --------------------------------------------------------------
        if self.resume and self.directories.curriculum_state_path.is_file():
            self.curriculum = Curriculum.load(
                self.directories.curriculum_state_path, self.config.curriculum
            )
        else:
            self.curriculum = Curriculum(self.config.curriculum)
        stage = self.curriculum.stage if not self.curriculum.finished else None
        self.clock.stage_id = self.curriculum.state.stage_id

        # ---- environments ---------------------------------------------------------------
        model_context = load_model_context()
        self.vec_env, self.samplers = build_vec_env(
            self.dataset_root,
            self.env_config,
            self.config,
            dataset=self.dataset,
            normalizer=self.normalizer,
            clock=self.clock,
            recorder=self.recorder,
            stage_id=self.curriculum.state.stage_id or "stage0",
            horizon=stage.horizon if stage else None,
            initialization_episode_fraction=(
                stage.initialization_episode_fraction if stage else None
            ),
        )

        self.evaluator = DevelopmentEvaluator(
            self.dataset_root,
            self.env_config,
            self.config,
            self.dataset,
            normalizer=self.normalizer,
            clock=self.clock,
            model_context=model_context,
        )

        # ---- model -------------------------------------------------------------------------
        if self.resume:
            model_path = self._resume_checkpoint_path()
            manifest = CheckpointManifest.load(self._manifest_path_for(model_path))
            assert_resumable(
                manifest,
                training_config=self.config,
                dataset_fingerprint=dataset_fingerprint,
                dataset_version=dataset_version,
                normalization_dir=self.directories.normalization,
                model_path=model_path,
            )
            self._resume_manifest = manifest
            self.model = load_ppo(model_path, self.vec_env, device=self.config.device)
            self.model.num_timesteps = int(manifest.global_timestep)
            self.model._num_timesteps_at_start = int(manifest.global_timestep)
        else:
            self.model = create_ppo(
                self.vec_env,
                self.config.ppo,
                seed=self.config.seed,
                device=self.config.device,
                verbose=self.verbose,
            )
        instrument_policy_inference(self.model, self.clock)

        self._dataset_fingerprint = dataset_fingerprint
        self._dataset_version = dataset_version
        self._write_static_artifacts()
        self._prepared = True

    def _write_static_artifacts(self) -> None:
        """resolved_config.json + the metadata manifests, written before any training happens."""
        resolved = self.config.as_dict()
        resolved["_status"] = "engineering_default"
        resolved["_note"] = (
            "Fully resolved run config: file values with every CLI override already applied. "
            "This is the authoritative record of what was run."
        )
        resolved["dataset_root"] = str(self.dataset_root)
        resolved["output_dir"] = str(self.directories.root)
        resolved["env_component_hashes"] = dict(self.env_config.component_hashes)
        resolved["command"] = list(self.command)
        resolved["resume"] = self.resume
        resolved["source_config"] = self.config.source_path
        dump_json(self.directories.resolved_config_path, resolved)

        seeds = seed_manifest(
            self.config.seed,
            ppo_seed=self.config.ppo.seed,
            evaluation_seed=self.config.evaluation.seed,
            sampler_seed=self.config.seed,
        )
        dump_json(self.directories.seed_manifest_path, seeds)
        write_package_versions(self.directories.package_versions_path)
        dump_json(self.directories.source_state_path, source_state())

        write_run_manifest(
            self.directories.run_manifest_path,
            command=self.command,
            dataset_root=self.dataset_root,
            dataset_fingerprint=self._dataset_fingerprint,
            dataset_version=self._dataset_version,
            split=self.config.split,
            config_hash=self.config.config_hash,
            env_config_name=self.config.env_config_name,
            env_component_hashes=dict(self.env_config.component_hashes),
            curriculum_hash=self.config.curriculum.config_hash,
            ppo_hash=self.config.ppo.config_hash,
            sampler_summary=self.samplers[0].pool_summary() if self.samplers else {},
            seeds=seeds,
            extra={
                "policy": describe_policy(self.model),
                "evaluation_set": self.evaluator.episode_summary() if self.evaluator else {},
                "curriculum": self.config.curriculum.as_dict(),
                "known_limitations": [
                    "tracking-window reset uses the Phase-1 locked-DLS prefix burn-in "
                    "(design strategy 2); hybrid prefix burn-in is not ablated yet",
                    "checkpoint selection uses an engineering score, not the paired "
                    "lexicographic research protocol",
                    "observation-build and safety-filter times are not instrumented "
                    "separately; they are reported jointly as env_overhead_time_ms",
                ],
            },
        )

    # ---- stage retargeting -------------------------------------------------------------

    def _retarget_samplers(self, stage) -> None:
        for sampler in self.samplers:
            sampler.set_stage(
                stage_id=stage.stage_id,
                horizon=stage.horizon,
                initialization_episode_fraction=stage.initialization_episode_fraction,
                reset_cursor=True,
            )
            sampler.set_cursor(self.curriculum.state.stage_episode_cursor)
        self.clock.stage_id = stage.stage_id

    # ---- run ---------------------------------------------------------------------------

    def run(self) -> TrainingResult:
        """Execute the curriculum. Returns a result even when a stage gate fails."""
        from stable_baselines3.common.callbacks import CallbackList

        self.prepare()
        started = time.perf_counter()
        start_timesteps = int(self.model.num_timesteps)
        target_timesteps = start_timesteps + self.config.total_timesteps
        stages_run: List[dict] = []
        violations: List[str] = []
        ok = True
        notes: List[str] = []

        while not self.curriculum.finished:
            if int(self.model.num_timesteps) >= target_timesteps:
                notes.append(
                    f"run budget of {self.config.total_timesteps} timesteps reached before the "
                    f"curriculum finished (stopped in stage {self.curriculum.state.stage_id!r})"
                )
                break

            stage = self.curriculum.stage
            self.curriculum.state.stage_id = stage.stage_id
            self._retarget_samplers(stage)

            remaining = min(
                self.curriculum.stage_budget_remaining(),
                target_timesteps - int(self.model.num_timesteps),
            )
            if remaining <= 0:
                remaining = 0

            stage_started = time.perf_counter()
            stage_start_timesteps = int(self.model.num_timesteps)

            clock_callback = RunClockCallback(
                self.clock, self.curriculum, stage_start_timestep=stage_start_timesteps
            )
            guard = NonFiniteGuardCallback()
            metrics_callback = TrainingMetricsCallback(
                self.logs["training_metrics"], self.clock, started_at=started
            )
            checkpoint_callback = CheckpointCallback(
                directories=self.directories,
                clock=self.clock,
                curriculum=self.curriculum,
                normalizer=self.normalizer,
                training_config=self.config,
                dataset_fingerprint=self._dataset_fingerprint,
                dataset_version=self._dataset_version,
                interval_steps=stage.checkpoint_interval_steps,
                keep_last=self.config.checkpoint_keep_last,
            )
            evaluation_callback = EvaluationCallback(
                evaluator=self.evaluator,
                log=self.logs["evaluation_history"],
                clock=self.clock,
                curriculum=self.curriculum,
                directories=self.directories,
                normalizer=self.normalizer,
                training_config=self.config,
                dataset_fingerprint=self._dataset_fingerprint,
                dataset_version=self._dataset_version,
                interval_steps=stage.evaluation_interval_steps,
                started_at=started,
            )
            callbacks = CallbackList(
                [
                    clock_callback,
                    guard,
                    metrics_callback,
                    checkpoint_callback,
                    evaluation_callback,
                ]
            )

            if remaining > 0:
                self.model.learn(
                    total_timesteps=remaining,
                    reset_num_timesteps=False,
                    callback=callbacks,
                    log_interval=1,
                )

            self.curriculum.state.stage_episode_cursor = (
                self.samplers[0].cursor if self.samplers else 0
            )

            if guard.violations:
                violations.extend(guard.violations)
                ok = False
                self.curriculum.state.status = "failed"
                stages_run.append(
                    self._stage_record(stage, stage_started, "non_finite_abort", None, [])
                )
                break

            # The gate needs evidence; if the interval never fired, evaluate once now.
            summary = evaluation_callback.last_summary
            if summary is None and self.config.evaluation.enabled:
                evaluation_callback.model = self.model
                summary = evaluation_callback.evaluate_now()

            passed, reasons = self.curriculum.evaluate_gate(summary)
            budget_spent = self.curriculum.stage_budget_exhausted()

            if passed and budget_spent:
                outcome = "passed"
                self.curriculum.advance()
            elif not budget_spent:
                outcome = "budget_not_spent"
                notes.append(
                    f"stage {stage.stage_id!r} stopped before its budget was spent "
                    f"({self.curriculum.state.stage_local_timestep}/{stage.timestep_budget})"
                )
            else:
                outcome = self.curriculum.fail_stage(reasons)
                if outcome == "restore_best_checkpoint" and self.directories.best_model_path.is_file():
                    self.model = load_ppo(
                        self.directories.best_model_path,
                        self.vec_env,
                        device=self.config.device,
                    )
                    instrument_policy_inference(self.model, self.clock)
                if outcome in ("abort", "stop"):
                    ok = False

            stages_run.append(
                self._stage_record(stage, stage_started, outcome, summary, reasons)
            )
            self.curriculum.save(self.directories.curriculum_state_path)

            if outcome in ("abort", "stop", "budget_not_spent"):
                break

        elapsed = time.perf_counter() - started
        steps_done = int(self.model.num_timesteps) - start_timesteps

        final_evaluation = None
        if self.config.evaluation.enabled:
            final_evaluation = self.evaluator.run(self.model)
            final_evaluation["selection_score"] = selection_score(final_evaluation)

        save_checkpoint(
            self.model,
            model_path=self.directories.final_model_path,
            manifest_path=self.directories.final_model_path.with_suffix(".manifest.json"),
            normalizer=self.normalizer,
            normalization_dir=self.directories.normalization,
            training_config=self.config,
            curriculum_state=self.curriculum.state,
            dataset_fingerprint=self._dataset_fingerprint,
            dataset_version=self._dataset_version,
            kind="final",
            packages=package_versions(),
        )
        self.curriculum.save(self.directories.curriculum_state_path)

        if self.recorder is not None and self.recorder.non_finite_rewards:
            violations.append(
                f"{self.recorder.non_finite_rewards} non-finite reward(s) recorded"
            )
            ok = False
        if final_evaluation is not None and not final_evaluation.get("all_metrics_finite", False):
            violations.append("final evaluation produced non-finite metrics")
            ok = False

        result = TrainingResult(
            ok=ok,
            output_dir=self.directories.root,
            total_timesteps=steps_done,
            elapsed_s=elapsed,
            steps_per_second=(steps_done / elapsed) if elapsed > 0 else float("nan"),
            final_model_path=self.directories.final_model_path,
            best_model_path=(
                self.directories.best_model_path
                if self.directories.best_model_path.is_file()
                else None
            ),
            normalization_dir=(
                self.directories.normalization if self.normalizer is not None else None
            ),
            final_evaluation=final_evaluation,
            curriculum_summary=self.curriculum.summary(),
            stages_run=stages_run,
            violations=violations,
            policy_summary=describe_policy(self.model),
            notes=notes,
        )
        dump_json(self.directories.metadata / "training_result.json", result.as_dict())
        return result

    def _stage_record(self, stage, stage_started, outcome, summary, reasons) -> dict:
        return {
            "stage_id": stage.stage_id,
            "horizon": stage.horizon,
            "budget": stage.timestep_budget,
            "stage_local_timestep": self.curriculum.state.stage_local_timestep,
            "global_timestep": int(self.model.num_timesteps),
            "outcome": outcome,
            "gate_failures": list(reasons or []),
            "elapsed_s": time.perf_counter() - stage_started,
            "evaluation": (
                {
                    key: summary.get(key)
                    for key in (
                        "standard_success_rate",
                        "degradation_rate",
                        "rescue_rate",
                        "safety_fallback_rate",
                        "mean_reward",
                        "all_metrics_finite",
                    )
                }
                if summary
                else None
            ),
        }

    def close(self) -> None:
        if self.evaluator is not None:
            self.evaluator.close()
        if self.vec_env is not None:
            self.vec_env.close()
