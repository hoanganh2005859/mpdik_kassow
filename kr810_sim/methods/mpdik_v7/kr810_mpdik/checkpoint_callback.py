"""Periodic checkpointing during training.

Every ``checkpoint_interval_timesteps`` (default 51200 = 25 rollouts of 2048) the callback writes

    checkpoints/checkpoint_0051200_steps.zip
    checkpoints/checkpoint_0051200_steps.manifest.json

Properties this callback guarantees:

- the interval is counted in *global* timesteps (``model.num_timesteps``), so with n_envs = 4 a
  checkpoint always lands on a rollout boundary and its name is the true timestep count;
- an existing, valid checkpoint file is never overwritten and never deleted -- if the file is
  already there the save is skipped and recorded as skipped;
- each checkpoint carries the full scheduler state, so ``--resume`` continues the same fixed
  walk over the 630 trials instead of restarting it;
- the callback never touches the model, the optimizer, the rollout buffer or the schedule; it
  only reads ``model.num_timesteps`` and writes files.

SB3 is imported lazily inside ``__new__`` so this module can be imported without torch present.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from kr810_mpdik.checkpoint import (
    checkpoint_basename,
    manifest_path_for,
    save_mpdik_checkpoint,
)

DEFAULT_CHECKPOINT_INTERVAL_TIMESTEPS = 51200


def checkpoint_paths(checkpoints_dir: Union[str, Path], global_timestep: int):
    """``(model_path, manifest_path)`` for one periodic checkpoint."""
    base = checkpoint_basename(global_timestep)
    model_path = Path(checkpoints_dir) / f"{base}.zip"
    return model_path, manifest_path_for(model_path)


class PeriodicCheckpointCallback:
    """Deferred-import shim: constructing this returns a real ``BaseCallback`` instance."""

    def __new__(cls, *args, **kwargs):
        from stable_baselines3.common.callbacks import BaseCallback

        class _Impl(BaseCallback):
            def __init__(
                self,
                checkpoints_dir: Union[str, Path],
                *,
                config,
                dataset,
                coordinator,
                raw_envs,
                interval_timesteps: int = DEFAULT_CHECKPOINT_INTERVAL_TIMESTEPS,
                total_timesteps_requested: Optional[int] = None,
                source_package_hashes: Optional[Dict[str, str]] = None,
                packages: Optional[Dict[str, str]] = None,
                notes: Optional[List[str]] = None,
                verbose: int = 0,
            ) -> None:
                super().__init__(verbose)
                self.checkpoints_dir = Path(checkpoints_dir)
                self.config = config
                self.dataset = dataset
                self.coordinator = coordinator
                self.raw_envs = raw_envs
                self.interval = max(1, int(interval_timesteps))
                self.total_timesteps_requested = total_timesteps_requested
                self.source_package_hashes = dict(source_package_hashes or {})
                self.packages = dict(packages or {})
                self.notes = list(notes or [])
                #: One record per checkpoint attempt: written or skipped.
                self.written: List[Dict[str, Any]] = []
                self._next_threshold = 0

            def _on_training_start(self) -> None:
                self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
                start = int(self.model.num_timesteps)
                # The first checkpoint is the first multiple of the interval strictly after the
                # timestep the run starts from (so a resumed run does not immediately re-save).
                self._next_threshold = ((start // self.interval) + 1) * self.interval

            def _current_position(self):
                states = [
                    env._trial_state for env in self.raw_envs
                    if getattr(env, "_trial_state", None) is not None
                ]
                if not states:
                    return None, None
                return int(states[0].trial_index), int(states[0].waypoint_index)

            def save_now(self, kind: str = "periodic_checkpoint") -> Optional[Dict[str, Any]]:
                timestep = int(self.model.num_timesteps)
                model_path, manifest_path = checkpoint_paths(self.checkpoints_dir, timestep)
                if model_path.is_file():
                    record = {
                        "global_timestep": timestep,
                        "checkpoint_path": str(model_path),
                        "manifest_path": str(manifest_path),
                        "status": "skipped_existing",
                        "reason": "a checkpoint file already exists at this timestep; existing "
                        "checkpoints are never overwritten or deleted",
                    }
                    self.written.append(record)
                    return record

                trial_index, waypoint_index = self._current_position()
                manifest = save_mpdik_checkpoint(
                    self.model,
                    model_path=model_path,
                    manifest_path=manifest_path,
                    config=self.config,
                    dataset=self.dataset,
                    global_timestep=timestep,
                    total_timesteps_requested=self.total_timesteps_requested,
                    kind=kind,
                    current_trial_index=trial_index,
                    current_waypoint_index=waypoint_index,
                    scheduler_state=self.coordinator.state(),
                    source_package_hashes=self.source_package_hashes,
                    packages=self.packages,
                    notes=self.notes,
                )
                record = {
                    "global_timestep": timestep,
                    "checkpoint_path": str(model_path),
                    "manifest_path": str(manifest_path),
                    "checkpoint_sha256": manifest.model_sha256,
                    "status": "written",
                }
                self.written.append(record)
                if self.verbose:
                    print(f"[checkpoint] {model_path.name} @ {timestep} timesteps")
                return record

            def _on_step(self) -> bool:
                if int(self.model.num_timesteps) >= self._next_threshold:
                    self.save_now()
                    while self._next_threshold <= int(self.model.num_timesteps):
                        self._next_threshold += self.interval
                return True

        return _Impl(*args, **kwargs)
