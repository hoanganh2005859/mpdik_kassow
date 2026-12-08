"""Assembly of the training environment stack.

    SRPPODLSEnv  ->  SamplingWrapper  ->  NormalizingWrapper  ->  Monitor  ->  DummyVecEnv

Every layer above the first is additive: strip them all and you get the Phase-1 environment,
unchanged, still performing the full locked DLS solve on every step. Nothing here shortcuts the
solver, substitutes a surrogate, or caches a solve across episodes.

``DummyVecEnv`` (sequential) rather than ``SubprocVecEnv`` is the default: a step is dominated by
MuJoCo kinematics inside one locked solve, the environments share a compiled model, and
process-per-env would both re-compile the model and make the episode stream harder to reproduce.
Parallel envs remain available by raising ``n_envs`` -- each gets its own sampler namespace so
their episode streams are independent and still reproducible.

Split safety is enforced twice on this path: ``DatasetV2`` screens the split at construction, and
the sampler re-asserts ``development`` independently. ``validation_authorized`` is never plumbed
through -- a training environment has no way to ask for it.
"""

from pathlib import Path
from typing import List, Optional, Union

from srpdik.config import EnvConfig
from srpdik.constants import SPLIT_DEVELOPMENT
from srpdik.data.dataset_v2 import DatasetV2
from srpdik.envs.srppo_dls_env import SRPPODLSEnv
from srpdik.exceptions import TrainingConfigError
from srpdik.kinematics.model_loader import ModelContext, load_model_context
from srpdik.training.config import TrainingConfig
from srpdik.training.normalization import ObservationNormalizer
from srpdik.training.run_state import RunClock
from srpdik.training.sampler import EpisodeSampler
from srpdik.training.wrappers import NormalizingWrapper, SamplingWrapper


def build_dataset(dataset_root: Union[str, Path], split: str = SPLIT_DEVELOPMENT) -> DatasetV2:
    """A development-split dataset handle. Training mode is not optional here."""
    if split != SPLIT_DEVELOPMENT:
        raise TrainingConfigError(
            f"training may only read {SPLIT_DEVELOPMENT!r}, got {split!r}"
        )
    return DatasetV2(Path(dataset_root), split=split, training_mode=True)


def build_sampler(
    dataset: DatasetV2,
    config: TrainingConfig,
    *,
    seed: Optional[int] = None,
    stage_id: str = "default",
    horizon: Optional[int] = None,
    initialization_episode_fraction: Optional[float] = None,
    namespace: str = "srpdik.training.sampler",
) -> EpisodeSampler:
    """Build a sampler from the validated training config."""
    sampler_config = config.sampler
    return EpisodeSampler(
        dataset,
        seed=config.seed if seed is None else int(seed),
        initialization_episode_fraction=(
            sampler_config.initialization_episode_fraction
            if initialization_episode_fraction is None
            else float(initialization_episode_fraction)
        ),
        horizon=sampler_config.horizon if horizon is None else int(horizon),
        max_burn_in_waypoints=sampler_config.max_burn_in_waypoints,
        trajectory_limit=sampler_config.trajectory_limit,
        trial_limit=sampler_config.trial_limit,
        balance_difficulties=sampler_config.balance_difficulties,
        stage_id=stage_id,
        namespace=namespace,
    )


def build_single_env(
    dataset_root: Union[str, Path],
    env_config: EnvConfig,
    sampler: EpisodeSampler,
    *,
    normalizer: Optional[ObservationNormalizer] = None,
    clock: Optional[RunClock] = None,
    recorder=None,
    model_context: Optional[ModelContext] = None,
):
    """One fully wrapped training environment (no vectorization, no Monitor)."""
    env = SRPPODLSEnv(
        Path(dataset_root),
        config=env_config,
        model_context=model_context if model_context is not None else load_model_context(),
    )
    sampled = SamplingWrapper(env, sampler, clock=clock, recorder=recorder)
    return NormalizingWrapper(sampled, normalizer, clock=clock, recorder=recorder)


def build_vec_env(
    dataset_root: Union[str, Path],
    env_config: EnvConfig,
    config: TrainingConfig,
    *,
    dataset: Optional[DatasetV2] = None,
    normalizer: Optional[ObservationNormalizer] = None,
    clock: Optional[RunClock] = None,
    recorder=None,
    n_envs: Optional[int] = None,
    stage_id: str = "default",
    horizon: Optional[int] = None,
    initialization_episode_fraction: Optional[float] = None,
    monitor: bool = True,
):
    """Build the vectorized training environment and return ``(vec_env, samplers)``.

    The samplers are handed back so the curriculum can retarget every environment's stage
    without rebuilding the stack -- rebuilding would re-compile the MuJoCo model and reset the
    episode stream.
    """
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv

    count = int(n_envs if n_envs is not None else config.n_envs)
    if count < 1:
        raise TrainingConfigError(f"n_envs must be >= 1, got {count}")

    shared_dataset = dataset if dataset is not None else build_dataset(dataset_root, config.split)
    shared_model = load_model_context()
    samplers: List[EpisodeSampler] = []
    factories = []

    for index in range(count):
        sampler = build_sampler(
            shared_dataset,
            config,
            stage_id=stage_id,
            horizon=horizon,
            initialization_episode_fraction=initialization_episode_fraction,
            namespace=f"srpdik.training.sampler.env{index}",
        )
        samplers.append(sampler)

        def make(sampler=sampler):
            env = build_single_env(
                dataset_root,
                env_config,
                sampler,
                normalizer=normalizer,
                clock=clock,
                recorder=recorder,
                model_context=shared_model,
            )
            return Monitor(env) if monitor else env

        factories.append(make)

    return DummyVecEnv(factories), samplers
