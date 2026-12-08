"""KR810-MPDIK-V7-REWARD-ONLY-DLS-FIRST-PPO-RESCUE-20D training: env assembly, PPO construction, checkpointing.

    MPDIKTrajectoryEnv (Dataset V5)  ->  Monitor  ->  DummyVecEnv  ->  SB3 PPO

Every ``env.step()`` is one PPO rescue attempt (one absolute joint seed, one full DLS solve, one
reward) on a waypoint whose mandatory DLS baseline already failed -- never a whole waypoint, and
never a baseline-success waypoint. Nothing in this module changes the observation, the action
mapping, the reward, the DLS parameters, the PPO hyperparameters or the success standard. What
changed from V4 is entirely the environment's own step semantics
(``srpdik.envs.mpdik_ppo_dls_env``); this module's orchestration concerns are unchanged:

- the dataset is selected by path (``--dataset-path``) and read from the extracted npz;
- trials are dealt by the fixed per-environment partition (no permutation, no seed involvement);
- ``n_envs`` is 4, so one rollout is 512 * 4 = 2048 transitions, split into 2 minibatches of
  1024 and trained for 3 epochs -> 6 optimizer minibatch updates per rollout;
- periodic checkpoints are written every 51200 timesteps with a full manifest;
- ``--resume`` restores the optimizer state, the timestep counter, the policy parameters and
  the scheduler position.

Because one PPO environment step is now one rescue attempt (not one waypoint, as in V4, and not
one of up to 1000 PPO-DLS cycles on every waypoint, as in V1-V3), the requested 400000 PPO
timesteps are spent exclusively on waypoints the DLS baseline could not solve alone --
baseline-success waypoints (the majority of Dataset V5) are processed and recorded without
consuming any of this budget. ``rescue_rate`` and the other V5 spec section 15 fields in the
training summary report this directly from the environments' own waypoint records, never as a
hard-coded estimate.

The internal reproducibility seed is locked to 11 and comes from ``configs/mpdik_ppo_v7.json``.
It seeds the actor/critic initialization, torch, numpy, gymnasium and PPO's action sampling. It
is not a CLI parameter, it does not select the dataset, and there is no multi-seed mode.
"""

import math
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from srpdik.exceptions import TrainingConfigError
from srpdik.kinematics.model_loader import load_model_context
from srpdik.mpdik_config import MPDIKFullConfig, load_mpdik_full_config
from srpdik.mpdik_constants import (
    ACTION_SCHEMA_VERSION,
    MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT,
    OBSERVATION_DIM,
    OBSERVATION_SCHEMA_VERSION,
    REWARD_SCHEMA_VERSION,
    WAYPOINTS_PER_TRIAL,
)

from kr810_mpdik.checkpoint import (
    MPDIK_STEP_PIPELINE,
    MPDIK_STEP_SEMANTICS,
    MPDIKCheckpointManifest,
    assert_mpdik_v7_compatible,
    manifest_path_for,
    resolve_checkpoint,
    save_mpdik_checkpoint,
)
from kr810_mpdik.checkpoint_callback import PeriodicCheckpointCallback
from kr810_mpdik.dataset_path_resolver import resolve_dataset_path
from kr810_mpdik.dataset_v5_loader import load_dataset_v5
from kr810_mpdik.reporting import (
    _median,
    _percentile,
    append_training_log,
    format_duration_hhmmss,
    load_source_trajectory_mapping,
    utc_now,
    write_json,
)
from kr810_mpdik.trajectory_coordinator import make_coordinator, scheduler_state_versions

PACKAGE_NAME = "kr810_mpdik_v7"
PACKAGE_VERSION = "7.0.0"

_ATTEMPT_BUCKETS = (
    ("rescue_attempt_1_to_10", 1, 10),
    ("rescue_attempt_11_to_50", 11, 50),
    ("rescue_attempt_51_to_100", 51, 100),
    ("rescue_attempt_101_to_300", 101, 300),
    ("rescue_attempt_301_to_1000", 301, 1000),
)


def build_mpdik_vec_env(
    dataset,
    config: MPDIKFullConfig,
    *,
    coordinator,
    n_envs: Optional[int] = None,
    monitor: bool = True,
):
    """Build the vectorized MPDIK training environment. Returns ``(vec_env, raw_envs)``."""
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv

    from srpdik.envs.mpdik_ppo_dls_env import MPDIKTrajectoryEnv

    count = int(n_envs if n_envs is not None else config.ppo.n_envs)
    if count < 1:
        raise TrainingConfigError(f"n_envs must be >= 1, got {count}")

    shared_model = load_model_context()
    raw_envs = []

    factories = []
    for rank in range(count):
        def make(rank=rank):
            env = MPDIKTrajectoryEnv(
                dataset,
                config=config,
                model_context=shared_model,
                scheduler=coordinator,
                env_rank=rank,
            )
            raw_envs.append(env)
            return Monitor(env) if monitor else env

        factories.append(make)

    return DummyVecEnv(factories), raw_envs


class _RescueStatsAccumulator:
    """Running record of every waypoint's DLS-first-rescue outcome across the whole run.

    Computes the V5 spec section 15 training-summary fields from the per-waypoint records each
    ``MPDIKTrajectoryEnv`` drains once per rollout. This is independent of
    ``TrajectoryCoordinator``, which tracks trial/waypoint *visit* counts, not rescue diagnostics.
    """

    def __init__(self) -> None:
        self.processed_waypoints = 0
        self.baseline_successful_waypoints = 0
        self.baseline_failed_waypoints = 0
        self.ppo_rescued_waypoints = 0
        self.ppo_unresolved_waypoints = 0
        self.non_finite_attempt_count = 0
        self.attempts_used: List[int] = []  # per baseline-failed waypoint
        self.attempt_to_success: List[int] = []  # per PPO-rescued waypoint
        self.attempt_buckets = {name: 0 for name, _, _ in _ATTEMPT_BUCKETS}
        #: {trial_index: {waypoint_index: success_bool}} -- kept only long enough to compute
        #: best-failure-propagation and consecutive-unresolved statistics; trimmed per trial.
        self._trial_waypoints: Dict[int, Dict[int, bool]] = {}
        self._trial_unresolved: Dict[int, List[int]] = {}
        self.best_failure_propagation_count = 0
        self.next_waypoint_success_after_propagation = 0
        self.maximum_consecutive_unresolved_waypoints = 0
        self.successful_waypoints = 0
        self.failed_waypoints = 0
        self.complete_trials: set = set()
        self.trials_seen: Dict[int, int] = {}  # trial_index -> waypoints recorded so far

    def _bucket(self, attempts_used: int) -> None:
        for name, low, high in _ATTEMPT_BUCKETS:
            if low <= attempts_used <= high:
                self.attempt_buckets[name] += 1
                return

    def record(self, records) -> None:
        for record in records:
            self.processed_waypoints += 1
            trial = int(record.get("trial_index", -1))
            waypoint = int(record.get("waypoint_index", -1))
            success = bool(record.get("waypoint_success", record.get("success", False)))

            if success:
                self.successful_waypoints += 1
            else:
                self.failed_waypoints += 1

            if record.get("baseline_success"):
                self.baseline_successful_waypoints += 1
            else:
                self.baseline_failed_waypoints += 1
                attempts_used = int(record.get("ppo_attempts_used", 0))
                self.attempts_used.append(attempts_used)
                self._bucket(attempts_used)
                self.non_finite_attempt_count += int(record.get("non_finite_attempts", 0))
                if record.get("ppo_rescue_success"):
                    self.ppo_rescued_waypoints += 1
                    successful_attempt = record.get("successful_attempt_index")
                    if successful_attempt is not None:
                        self.attempt_to_success.append(int(successful_attempt))
                else:
                    self.ppo_unresolved_waypoints += 1
                    self.best_failure_propagation_count += 1
                    self._trial_unresolved.setdefault(trial, []).append(waypoint)

            trial_map = self._trial_waypoints.setdefault(trial, {})
            trial_map[waypoint] = success
            self.trials_seen[trial] = self.trials_seen.get(trial, 0) + 1

            if self.trials_seen[trial] >= 200:
                self._finalize_trial(trial)

    def _finalize_trial(self, trial: int) -> None:
        """Fold a fully-recorded trial's per-waypoint successes into the propagation and
        consecutive-unresolved statistics, then drop its per-waypoint bookkeeping.
        """
        trial_map = self._trial_waypoints.pop(trial, {})
        if trial_map and all(trial_map.get(k, False) for k in range(200)):
            self.complete_trials.add(trial)

        unresolved = self._trial_unresolved.pop(trial, [])
        for waypoint in unresolved:
            if trial_map.get(waypoint + 1, False):
                self.next_waypoint_success_after_propagation += 1

        run = 0
        for k in range(200):
            if not trial_map.get(k, True) and k in trial_map:
                run += 1
                self.maximum_consecutive_unresolved_waypoints = max(
                    self.maximum_consecutive_unresolved_waypoints, run
                )
            else:
                run = 0

    def summary(self) -> dict:
        failed_exposed = self.baseline_failed_waypoints
        rescue_rate = (
            self.ppo_rescued_waypoints / failed_exposed if failed_exposed else 0.0
        )
        summary = {
            "processed_waypoints": self.processed_waypoints,
            "baseline_successful_waypoints": self.baseline_successful_waypoints,
            "baseline_failed_waypoints": self.baseline_failed_waypoints,
            "failed_waypoints_exposed_to_ppo": failed_exposed,
            "ppo_rescued_waypoints": self.ppo_rescued_waypoints,
            "ppo_unresolved_waypoints": self.ppo_unresolved_waypoints,
            "rescue_rate": rescue_rate,
            "mean_attempts_per_failed_waypoint": (
                sum(self.attempts_used) / len(self.attempts_used) if self.attempts_used else 0.0
            ),
            "median_attempts_per_failed_waypoint": _median(self.attempts_used),
            "p95_attempts_per_failed_waypoint": _percentile(self.attempts_used, 0.95),
            "mean_attempt_to_success": (
                sum(self.attempt_to_success) / len(self.attempt_to_success)
                if self.attempt_to_success
                else 0.0
            ),
            "median_attempt_to_success": _median(self.attempt_to_success),
            "p95_attempt_to_success": _percentile(self.attempt_to_success, 0.95),
            "best_failure_propagation_count": self.best_failure_propagation_count,
            "next_waypoint_success_after_best_failure_propagation": self.next_waypoint_success_after_propagation,
            "maximum_consecutive_unresolved_waypoints": self.maximum_consecutive_unresolved_waypoints,
            "successful_waypoints": self.successful_waypoints,
            "failed_waypoints": self.failed_waypoints,
            "complete_trajectory_runs": len(self.complete_trials),
            "non_finite_attempt_count": self.non_finite_attempt_count,
        }
        summary.update(self.attempt_buckets)
        return summary


#: Serializes every trajectory-completion print line (V7 spec section 9): SB3's own callback
#: sequence is single-threaded for a DummyVecEnv, but this lock is cheap insurance against any
#: future multi-process/thread trainer interleaving two trajectories' output mid-line.
_TRAJECTORY_LOG_LOCK = threading.Lock()


class _TrainingLogCallback:
    """Deferred-import shim so this module imports without SB3 present.

    Drains each environment's completed-waypoint records once per rollout, feeds them to the
    coordinator's coverage counters and the rescue stats accumulator, appends one JSON-lines
    training-log record, and -- V7 spec section 9 -- prints one compact console line every time an
    env finishes a whole 200-waypoint trajectory. Never changes the scheduler, the rollout, or
    what PPO sees; this is read-only observation of the same records the other accumulators use.
    """

    def __new__(cls, *args, **kwargs):
        from stable_baselines3.common.callbacks import BaseCallback

        class _Impl(BaseCallback):
            def __init__(
                self, log_path, raw_envs, coordinator, rescue_stats, log_frequency,
                *, trajectory_map=None, trajectory_log_every: int = 1,
                waypoints_per_trial: int = WAYPOINTS_PER_TRIAL, verbose=0,
            ):
                super().__init__(verbose)
                self.log_path = log_path
                self.raw_envs = raw_envs
                self.coordinator = coordinator
                self.rescue_stats = rescue_stats
                self.log_frequency = max(1, int(log_frequency))
                self.rollouts = 0
                self.trajectory_map = dict(trajectory_map or {})
                self.trajectory_log_every = max(1, int(trajectory_log_every))
                self.waypoints_per_trial = int(waypoints_per_trial)
                self._start_time = time.time()
                #: (env_rank, trial_index) -> accumulated PPO reward across every rescue attempt
                #: (every env.step() call), read from SB3's own per-step reward/info arrays --
                #: never re-derived from the once-per-waypoint records below.
                self._reward_acc: Dict[tuple, float] = {}
                #: (env_rank, trial_index) -> in-progress trajectory accumulator (waypoint counts,
                #: baseline/rescue/unresolved counts, attempts-used list for baseline failures).
                #: Persists across rollout boundaries since a trajectory can span several rollouts.
                self._trial_progress: Dict[tuple, dict] = {}
                self._trajectories_completed = 0

            def _on_step(self) -> bool:
                infos = self.locals.get("infos") or []
                rewards = self.locals.get("rewards")
                if rewards is None:
                    return True
                for env_rank, (info, reward) in enumerate(zip(infos, rewards)):
                    trial_index = info.get("trial_index") if isinstance(info, dict) else None
                    if trial_index is None:
                        continue
                    key = (env_rank, int(trial_index))
                    self._reward_acc[key] = self._reward_acc.get(key, 0.0) + float(reward)
                return True

            def _progress_for(self, env_rank: int, trial_index: int) -> dict:
                key = (env_rank, trial_index)
                progress = self._trial_progress.get(key)
                if progress is None:
                    progress = {
                        "wp_count": 0, "wp_success": 0, "baseline": 0,
                        "rescued": 0, "unresolved": 0, "attempts_failed": [],
                    }
                    self._trial_progress[key] = progress
                return progress

            def _emit_trajectory_line(self, env_rank: int, trial_index: int, progress: dict) -> None:
                self._trajectories_completed += 1
                if self._trajectories_completed % self.trajectory_log_every != 0:
                    return
                trajectory_id = self.trajectory_map.get(trial_index, str(trial_index))
                attempts_failed = progress["attempts_failed"]
                mean_attempts_failed = (
                    sum(attempts_failed) / len(attempts_failed) if attempts_failed else 0.0
                )
                reward_sum = self._reward_acc.get((env_rank, trial_index), 0.0)
                elapsed = format_duration_hhmmss(time.time() - self._start_time)
                line = (
                    f"[train | env {env_rank} | trial {trial_index + 1}/{int(self.coordinator.num_trials)} "
                    f"| traj {trajectory_id}] "
                    f"wp_success={progress['wp_success']}/{self.waypoints_per_trial} | "
                    f"baseline={progress['baseline']} | rescued={progress['rescued']} | "
                    f"unresolved={progress['unresolved']} | "
                    f"mean_attempts_failed={mean_attempts_failed:.2f} | "
                    f"reward_sum={reward_sum:.3f} | "
                    f"timesteps={int(self.model.num_timesteps)} | elapsed={elapsed}"
                )
                with _TRAJECTORY_LOG_LOCK:
                    print(line, flush=True)

            def _record_trajectory_progress(self, records) -> None:
                for record in records:
                    trial_index = int(record.get("trial_index", -1))
                    env_rank = int(record.get("env_rank", -1))
                    if env_rank < 0:
                        # Waypoint records themselves do not carry env_rank; recovered from the
                        # owning env object at drain time instead (see _on_rollout_end below).
                        continue
                    progress = self._progress_for(env_rank, trial_index)
                    progress["wp_count"] += 1
                    if record.get("waypoint_success", record.get("success")):
                        progress["wp_success"] += 1
                    if record.get("baseline_success"):
                        progress["baseline"] += 1
                    else:
                        attempts_used = int(record.get("ppo_attempts_used", 0))
                        progress["attempts_failed"].append(attempts_used)
                        if record.get("ppo_rescue_success"):
                            progress["rescued"] += 1
                        else:
                            progress["unresolved"] += 1
                    if progress["wp_count"] >= self.waypoints_per_trial:
                        self._emit_trajectory_line(env_rank, trial_index, progress)
                        self._trial_progress.pop((env_rank, trial_index), None)
                        self._reward_acc.pop((env_rank, trial_index), None)

            def _on_rollout_end(self) -> None:
                self.rollouts += 1
                records = []
                for env in self.raw_envs:
                    drained = env.drain_waypoint_records()
                    for record in drained:
                        record["env_rank"] = int(env.env_rank)
                    records.extend(drained)
                self.coordinator.record_waypoints(records)
                self.rescue_stats.record(records)
                self._record_trajectory_progress(records)
                succeeded = sum(1 for r in records if r.get("waypoint_success", r.get("success")))
                if self.rollouts % self.log_frequency == 0 or records:
                    stats = self.coordinator.statistics()
                    append_training_log(
                        self.log_path,
                        {
                            "timestamp_utc": utc_now(),
                            "rollout": self.rollouts,
                            "num_timesteps": int(self.model.num_timesteps),
                            "waypoints_completed_in_rollout": len(records),
                            "waypoints_succeeded_in_rollout": succeeded,
                            "trials_issued": stats["trials_issued"],
                            "dataset_pass_count": stats["dataset_pass_count"],
                            "unique_trials_visited": stats["unique_trials_visited"],
                            "unique_waypoints_visited": stats["unique_waypoints_visited"],
                            "waypoint_visit_count": stats["waypoint_visit_count"],
                        },
                    )

        return _Impl(*args, **kwargs)


class _PPOUpdateCounter:
    """Counts PPO gradient updates and asserts policy/value losses stay finite."""

    def __new__(cls, *args, **kwargs):
        from stable_baselines3.common.callbacks import BaseCallback

        class _Impl(BaseCallback):
            def __init__(self, verbose=0):
                super().__init__(verbose)
                self.updates = 0
                self.loss_records = []
                self.non_finite = []

            def _on_step(self) -> bool:
                return True

            def _on_rollout_end(self) -> None:
                # Called before train(); the previous update's values are already logged.
                values = {}
                name_to_value = getattr(self.model.logger, "name_to_value", {})
                for key in ("train/policy_gradient_loss", "train/value_loss",
                            "train/entropy_loss", "train/loss", "train/approx_kl"):
                    if key in name_to_value:
                        value = float(name_to_value[key])
                        values[key] = value
                        if not math.isfinite(value):
                            self.non_finite.append((self.updates, key, value))
                if values:
                    self.updates += 1
                    self.loss_records.append(
                        {"update": self.updates,
                         "num_timesteps": int(self.model.num_timesteps), **values}
                    )

        return _Impl(*args, **kwargs)


def expected_actual_timesteps(requested: int, rollout_size: int) -> int:
    """SB3 always finishes the rollout it started: ceil(requested / rollout) * rollout."""
    rollout = max(1, int(rollout_size))
    return int(math.ceil(int(requested) / rollout) * rollout)


def train_mpdik(
    *,
    output_dir: Union[str, Path],
    dataset_path: Optional[Union[str, Path]] = None,
    config: Optional[MPDIKFullConfig] = None,
    total_timesteps: Optional[int] = None,
    checkpoint_interval_timesteps: Optional[int] = None,
    device: Optional[str] = None,
    resume: Optional[Union[str, Path]] = None,
    log_frequency: int = 1,
    trajectory_log_every: int = 1,
    smoke: bool = False,
    source_package_hashes: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Run one KR810-MPDIK-V7-REWARD-ONLY-DLS-FIRST-PPO-RESCUE-20D training job. Returns a summary dict (also
    written to disk).
    """
    from stable_baselines3.common.callbacks import CallbackList
    from stable_baselines3.common.utils import set_random_seed

    from srpdik.training.mpdik_ppo_factory import create_mpdik_ppo, load_mpdik_ppo

    config = config if config is not None else load_mpdik_full_config()
    config.assert_standard_consistency()

    out_dir = Path(output_dir)
    models_dir = out_dir / "models"
    checkpoints_dir = out_dir / "checkpoints"
    logs_dir = out_dir / "logs"
    for directory in (models_dir, checkpoints_dir, logs_dir):
        directory.mkdir(parents=True, exist_ok=True)

    # --- dataset: path is the only selector, and it is validated before PPO exists -----------
    resolved = resolve_dataset_path(dataset_path)
    dataset = load_dataset_v5(resolved)
    trajectory_map = load_source_trajectory_mapping(dataset.dataset_directory)

    env_count = int(config.ppo.n_envs)
    rollout_size = int(config.ppo.n_steps) * env_count
    minibatches_per_epoch = rollout_size // int(config.ppo.batch_size)
    optimizer_updates_per_rollout = minibatches_per_epoch * int(config.ppo.n_epochs)

    minimum_smoke = config.ppo.minimum_smoke_timesteps  # 2 * n_steps * n_envs
    if smoke:
        requested = int(total_timesteps) if total_timesteps is not None else minimum_smoke
        if requested < minimum_smoke:
            requested = minimum_smoke
    else:
        requested = int(
            total_timesteps if total_timesteps is not None else config.ppo.total_timesteps_requested
        )

    interval = int(
        checkpoint_interval_timesteps
        if checkpoint_interval_timesteps is not None
        else config.ppo.checkpoint_interval_timesteps
    )
    if interval < 1:
        raise TrainingConfigError(
            f"checkpoint-interval-timesteps must be >= 1, got {interval}"
        )

    # --- the locked internal reproducibility seed --------------------------------------------
    reproducibility_seed = int(config.ppo.seed)
    set_random_seed(reproducibility_seed)

    resume_state = None
    resume_manifest = None
    model_path = None
    if resume is not None:
        model_path, manifest_path = resolve_checkpoint(resume)
        resume_manifest = MPDIKCheckpointManifest.load(manifest_path)
        assert_mpdik_v7_compatible(
            resume_manifest,
            config=config,
            dataset_npz_sha256=dataset.npz_sha256,
            model_path=model_path,
        )
        resume_state = dict(resume_manifest.scheduler_state or {})

    coordinator = make_coordinator(
        num_trials=int(config.environment.num_trials),
        n_envs=env_count,
        resume_state=resume_state,
    )
    rescue_stats = _RescueStatsAccumulator()

    vec_env, raw_envs = build_mpdik_vec_env(
        dataset, config, coordinator=coordinator, n_envs=env_count
    )
    try:
        if resume_manifest is not None:
            model = load_mpdik_ppo(
                model_path, env=vec_env, device=str(device or config.ppo.device)
            )
            reset_num_timesteps = False
            resumed_from_timestep = int(resume_manifest.global_timestep)
        else:
            model = create_mpdik_ppo(
                vec_env, config.ppo, seed=reproducibility_seed, device=device
            )
            reset_num_timesteps = True
            resumed_from_timestep = 0

        vec_env.seed(reproducibility_seed)
        vec_env.action_space.seed(reproducibility_seed)

        # ``--total-timesteps`` is always the TOTAL budget of the run, not an increment. SB3
        # treats ``learn(total_timesteps=N, reset_num_timesteps=False)`` as "N more timesteps",
        # so a resumed run is given only what is left to reach the requested total.
        learn_budget = requested - resumed_from_timestep
        if resumed_from_timestep and learn_budget <= 0:
            raise TrainingConfigError(
                "nothing left to train: the checkpoint is already at "
                f"{resumed_from_timestep} timesteps and --total-timesteps is {requested}. "
                "Raise --total-timesteps above the checkpoint's timestep to continue training."
            )

        log_path = logs_dir / "training_log.jsonl"
        log_callback = _TrainingLogCallback(
            log_path, raw_envs, coordinator, rescue_stats, log_frequency,
            trajectory_map=trajectory_map, trajectory_log_every=trajectory_log_every,
            waypoints_per_trial=int(config.environment.waypoints_per_trial),
        )
        update_counter = _PPOUpdateCounter()
        checkpoint_callback = PeriodicCheckpointCallback(
            checkpoints_dir,
            config=config,
            dataset=dataset,
            coordinator=coordinator,
            raw_envs=raw_envs,
            interval_timesteps=interval,
            total_timesteps_requested=requested,
            source_package_hashes=source_package_hashes,
            packages={PACKAGE_NAME: PACKAGE_VERSION},
            notes=[
                "smoke run -- not a research result" if smoke else "full training run",
                "failure-transition policy: dls_first_ppo_rescue_best_failure_propagation",
            ],
        )
        callbacks = [log_callback, update_counter, checkpoint_callback]

        model.learn(
            total_timesteps=learn_budget,
            callback=CallbackList(callbacks),
            reset_num_timesteps=reset_num_timesteps,
        )
        actual_timesteps = int(model.num_timesteps)

        # Drain anything the last rollout produced after the final callback pass.
        trailing = []
        for env in raw_envs:
            trailing.extend(env.drain_waypoint_records())
        coordinator.record_waypoints(trailing)
        rescue_stats.record(trailing)

        final_model_path = models_dir / "final_model.zip"
        final_manifest_path = manifest_path_for(final_model_path)
        states = [e._trial_state for e in raw_envs if e._trial_state is not None]
        manifest = save_mpdik_checkpoint(
            model,
            model_path=final_model_path,
            manifest_path=final_manifest_path,
            config=config,
            dataset=dataset,
            global_timestep=actual_timesteps,
            total_timesteps_requested=requested,
            kind="smoke_final" if smoke else "final",
            current_trial_index=(states[0].trial_index if states else None),
            current_waypoint_index=(states[0].waypoint_index if states else None),
            scheduler_state=coordinator.state(),
            source_package_hashes=source_package_hashes,
            packages={PACKAGE_NAME: PACKAGE_VERSION},
            notes=[
                "smoke run -- not a research result" if smoke else "full training run",
                "failure-transition policy: dls_first_ppo_rescue_best_failure_propagation",
            ],
        )

        completed_rollouts = (actual_timesteps - resumed_from_timestep) // rollout_size
        checkpoints_written: List[dict] = list(checkpoint_callback.written)

        summary = {
            "method": "KR810-MPDIK-V7-REWARD-ONLY-DLS-FIRST-PPO-RESCUE-20D",
            "mpdik_step_semantics": MPDIK_STEP_SEMANTICS,
            "mpdik_step_pipeline": list(MPDIK_STEP_PIPELINE),
            "package": PACKAGE_NAME,
            "package_version": PACKAGE_VERSION,
            "smoke": bool(smoke),

            # --- schema identity -------------------------------------------------------------
            "observation_dim": OBSERVATION_DIM,
            "observation_schema_version": OBSERVATION_SCHEMA_VERSION,
            "action_schema_version": ACTION_SCHEMA_VERSION,
            "reward_schema_version": REWARD_SCHEMA_VERSION,
            "dls_max_iterations": int(config.reward.dls_max_iterations),
            "max_ppo_attempts_per_failed_waypoint": MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT,

            # --- timestep accounting -------------------------------------------------------
            "requested_total_timesteps": requested,
            "actual_total_timesteps": actual_timesteps,
            "expected_actual_total_timesteps": resumed_from_timestep
            + expected_actual_timesteps(learn_budget, rollout_size),
            "ppo_attempt_count": actual_timesteps,
            "learn_budget_timesteps": learn_budget,
            "resumed_from_timestep": resumed_from_timestep,
            "rollout_size": rollout_size,
            "completed_rollouts": int(completed_rollouts),
            "number_of_completed_rollouts": int(completed_rollouts),
            "minibatches_per_epoch": minibatches_per_epoch,
            "optimizer_updates_per_rollout": optimizer_updates_per_rollout,
            "optimizer_updates": int(completed_rollouts) * optimizer_updates_per_rollout,
            "minimum_smoke_timesteps": minimum_smoke,

            # --- PPO geometry --------------------------------------------------------------
            "n_envs": env_count,
            "n_steps": int(config.ppo.n_steps),
            "batch_size": int(config.ppo.batch_size),
            "n_epochs": int(config.ppo.n_epochs),
            "learning_rate": config.ppo.learning_rate,
            "gamma": config.ppo.gamma,
            "gae_lambda": config.ppo.gae_lambda,
            "clip_range": config.ppo.clip_range,
            "ent_coef": config.ppo.ent_coef,
            "actor_hidden_layers": list(config.ppo.actor_hidden_layers),
            "critic_hidden_layers": list(config.ppo.critic_hidden_layers),
            "activation": config.ppo.activation,
            "device": str(model.device),
            "ppo_updates_observed": int(update_counter.updates),
            "loss_records": update_counter.loss_records,
            "non_finite_losses": update_counter.non_finite,
            "non_finite_loss_count": len(update_counter.non_finite),

            # --- seed policy ---------------------------------------------------------------
            "reproducibility_seed_locked": reproducibility_seed,
            "seed_cli_supported": False,
            "multi_seed_supported": False,
            "seed_is_dataset_selector": False,
            "dataset_selected_by_path": True,

            # --- dataset -------------------------------------------------------------------
            **dataset.as_dict(),
            "dataset_path_requested": resolved.requested,
            "dataset_role": "fixed_mpdik_training_and_evaluation_task_set",

            # --- scheduler coverage --------------------------------------------------------
            "scheduler": coordinator.summary(),
            "scheduler_state": coordinator.state(),
            **scheduler_state_versions(),

            # --- rescue statistics over the whole run (V5 spec section 15) -----------------
            **rescue_stats.summary(),

            # --- standard ------------------------------------------------------------------
            "standard_name": config.standard["name"],
            "standard_position_threshold_m": config.standard["position_threshold_m"],
            "standard_orientation_threshold_deg": config.standard["orientation_threshold_deg"],
            "trajectory_failure_transition_policy": config.environment.recovery_policy,

            # --- outputs -------------------------------------------------------------------
            "output_dir": str(out_dir),
            "checkpoint_interval_timesteps": interval,
            "checkpoints_dir": str(checkpoints_dir),
            "checkpoints_written": checkpoints_written,
            "checkpoint_count": sum(
                1 for c in checkpoints_written if c.get("status") == "written"
            ),
            "final_model_path": str(final_model_path),
            "final_model_manifest_path": str(final_manifest_path),
            "final_model_sha256": manifest.model_sha256,
            "training_log_path": str(log_path),
            "resumed_from": (str(resume) if resume is not None else None),
            "component_hashes": config.component_hashes,
            "started_utc": manifest.training_timestamp_utc,
        }
        write_json(out_dir / "training_summary.json", summary)
        write_json(out_dir / "training_manifest.json", manifest.as_dict())
        return summary
    finally:
        vec_env.close()
