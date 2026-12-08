"""MPDIK-PPO-DLS training loop: env assembly, PPO construction, checkpointing.

    MPDIKPointIKEnv / MPDIKTrajectoryEnv  ->  Monitor  ->  DummyVecEnv  ->  SB3 PPO

No normalization wrapper, no curriculum, no sampler-balancing infrastructure: the 18-D MPDIK
observation is already bounded by construction (paper's own scales), and the paper's training
protocol is a single fixed Point-IK distribution, not a curriculum. ``DummyVecEnv`` is used
(sequential, one process) for the same reason the legacy SR-PPO stack uses it -- one step is
dominated by MuJoCo kinematics inside at most one DLS update, and a compiled model is shared
across envs.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from srpdik.data.dataset_v2 import DatasetV2
from srpdik.data.point_ik_dataset import PointIKDatasetV2
from srpdik.envs.mpdik_ppo_dls_env import MPDIKPointIKEnv, MPDIKTrajectoryEnv
from srpdik.exceptions import TrainingConfigError
from srpdik.kinematics.model_loader import load_model_context
from srpdik.mpdik_config import MPDIKFullConfig
from srpdik.training.mpdik_checkpoint import save_mpdik_checkpoint
from srpdik.training.mpdik_ppo_factory import create_mpdik_ppo


def build_mpdik_vec_env(
    dataset_root: Union[str, Path],
    config: MPDIKFullConfig,
    *,
    n_envs: Optional[int] = None,
    monitor: bool = True,
):
    """Build the vectorized MPDIK training environment. Returns the SB3 ``VecEnv``."""
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv

    count = int(n_envs if n_envs is not None else config.ppo.n_envs)
    if count < 1:
        raise TrainingConfigError(f"n_envs must be >= 1, got {count}")

    shared_model = load_model_context()
    task_mode = config.environment.task_mode
    env_cls = MPDIKPointIKEnv if task_mode == "point_ik" else MPDIKTrajectoryEnv

    factories = []
    for _ in range(count):
        def make(env_cls=env_cls):
            env = env_cls(dataset_root, config=config, model_context=shared_model)
            return Monitor(env) if monitor else env

        factories.append(make)

    return DummyVecEnv(factories)


def _dataset_identity(dataset_root: Union[str, Path], config: MPDIKFullConfig) -> Dict[str, str]:
    if config.environment.task_mode == "point_ik":
        dataset = PointIKDatasetV2(
            Path(dataset_root),
            split=config.environment.split,
            training_mode=config.environment.training_mode,
        )
    else:
        dataset = DatasetV2(
            Path(dataset_root),
            split=config.environment.split,
            training_mode=config.environment.training_mode,
        )
    return {
        "fingerprint": dataset.manifest_fingerprint(),
        "version": dataset.version,
        "split": dataset.split,
    }


def train_mpdik(
    dataset_root: Union[str, Path],
    config: MPDIKFullConfig,
    *,
    output_dir: Union[str, Path],
    total_timesteps: Optional[int] = None,
    n_envs: Optional[int] = None,
    checkpoint_every: Optional[int] = None,
) -> Dict[str, Any]:
    """Run one MPDIK-PPO-DLS training job. Returns a summary dict (also written to disk).

    ``total_timesteps`` defaults to ``config.ppo.total_timesteps_requested``; SB3 rounds the
    *actual* trained timesteps up to a whole number of rollouts (``n_steps * n_envs``) -- both
    the requested and the actual values are logged, never hidden (prompt section 10).
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    requested = int(total_timesteps if total_timesteps is not None else config.ppo.total_timesteps_requested)
    env_count = int(n_envs if n_envs is not None else config.ppo.n_envs)

    vec_env = build_mpdik_vec_env(dataset_root, config, n_envs=env_count)
    try:
        model = create_mpdik_ppo(vec_env, config.ppo, seed=config.ppo.seed)

        checkpoint_paths: List[str] = []
        if checkpoint_every and checkpoint_every > 0:
            from stable_baselines3.common.callbacks import CheckpointCallback

            callback = CheckpointCallback(
                save_freq=max(1, checkpoint_every // env_count),
                save_path=str(models_dir),
                name_prefix="mpdik_checkpoint",
            )
            model.learn(total_timesteps=requested, callback=callback)
        else:
            model.learn(total_timesteps=requested)

        actual_timesteps = int(model.num_timesteps)

        identity = _dataset_identity(dataset_root, config)
        final_model_path = models_dir / "final_model.zip"
        manifest_path = models_dir / "final_model.manifest.json"
        manifest = save_mpdik_checkpoint(
            model,
            model_path=final_model_path,
            manifest_path=manifest_path,
            ppo_config_hash=config.ppo.config_hash,
            env_config_hash=config.environment.config_hash,
            dataset_fingerprint=identity["fingerprint"],
            dataset_version=identity["version"],
            split=identity["split"],
            task_mode=config.environment.task_mode,
            seed=config.ppo.seed,
            global_timestep=actual_timesteps,
            kind="final",
        )

        summary = {
            "method": "MPDIK-PPO-DLS",
            "total_timesteps_requested": requested,
            "total_timesteps_actual": actual_timesteps,
            "n_envs": env_count,
            "n_steps": config.ppo.n_steps,
            "batch_size": config.ppo.batch_size,
            "seed": config.ppo.seed,
            "task_mode": config.environment.task_mode,
            "dataset": identity,
            "final_model_path": str(final_model_path),
            "final_model_manifest_path": str(manifest_path),
            "checkpoint_paths": checkpoint_paths,
            "component_hashes": config.component_hashes,
        }
        from srpdik.utils.json_io import dump_json

        dump_json(out_dir / "training_summary.json", summary)
        return summary
    finally:
        vec_env.close()
