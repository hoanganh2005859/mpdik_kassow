"""Training / PPO / curriculum config loading and validation.

Same contract as ``srpdik.config``: fail-closed, no silent defaults, and every value declares
``"_status": "engineering_default"`` until real tuning provenance exists. Nothing in the
training stack reads a raw dict -- callers get a validated dataclass or an exception.

Three file kinds live here:

- **PPO block** (``ppo-v1.0.0``): optimizer/rollout hyperparameters plus the network shape.
- **Curriculum** (``curriculum-v1.0.0``): the ordered horizon stages and their gates.
- **Training config** (``train-v1.0.0``): the run itself -- which env config, which PPO block
  (inline or by filename), which curriculum (inline or by filename), the SR-specific episode
  mix, normalization, evaluation, checkpointing and logging.

The dataset root is deliberately absent from every one of them; it is always an explicit CLI
argument, exactly as in Phase 1.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from srpdik.constants import (
    ACTION_DIM,
    MODE_INITIALIZATION,
    MODE_TRACKING,
    OBSERVATION_DIM,
    OBSERVATION_SCHEMA_VERSION,
    SPLIT_DEVELOPMENT,
)
from srpdik.exceptions import TrainingConfigError
from srpdik.paths import config_path
from srpdik.utils.checksum import sha256_payload
from srpdik.utils.json_io import load_json

PPO_SCHEMA_VERSION = "ppo-v1.0.0"
TRAIN_SCHEMA_VERSION = "train-v1.0.0"
CURRICULUM_SCHEMA_VERSION = "curriculum-v1.0.0"

_ALLOWED_STATUS = "engineering_default"
_TUNED_STATUSES = {"tuned", "optimal", "validated", "locked"}

#: Design section 13: the locked curriculum horizon ladder.
CURRICULUM_HORIZONS: Tuple[int, ...] = (1, 8, 32, 128, 400)

_ALLOWED_ACTIVATIONS = {"tanh", "relu", "elu", "gelu"}
_ALLOWED_DEVICES = {"cpu", "cuda", "auto"}
_ALLOWED_POLICY_CLASSES = {"MlpPolicy"}
_ALLOWED_ROLLBACK = {"restore_best_checkpoint", "retry_stage", "abort_run", "none"}


# ---------------------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------------------


def _require(block: dict, key: str, source: str):
    if not isinstance(block, dict) or key not in block:
        raise TrainingConfigError(f"{source}: missing required key {key!r}")
    return block[key]


def _positive_int(value, name: str, source: str) -> int:
    number = int(value)
    if number <= 0:
        raise TrainingConfigError(f"{source}: {name} must be a positive integer, got {value!r}")
    return number


def _non_negative_int(value, name: str, source: str) -> int:
    number = int(value)
    if number < 0:
        raise TrainingConfigError(f"{source}: {name} must be >= 0, got {value!r}")
    return number


def _positive_float(value, name: str, source: str) -> float:
    number = float(value)
    if not np.isfinite(number) or number <= 0.0:
        raise TrainingConfigError(f"{source}: {name} must be finite and > 0, got {value!r}")
    return number


def _non_negative_float(value, name: str, source: str) -> float:
    number = float(value)
    if not np.isfinite(number) or number < 0.0:
        raise TrainingConfigError(f"{source}: {name} must be finite and >= 0, got {value!r}")
    return number


def _unit_float(value, name: str, source: str) -> float:
    number = float(value)
    if not np.isfinite(number) or not 0.0 <= number <= 1.0:
        raise TrainingConfigError(f"{source}: {name} must be in [0, 1], got {value!r}")
    return number


def _finite_float(value, name: str, source: str) -> float:
    """A real-valued config field with no sign restriction (e.g. ``log_std_init``).

    Still fail-closed: a non-numeric value or NaN/Inf is a config error, not a silent ``float()``
    exception surfacing from deep inside parsing.
    """
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise TrainingConfigError(f"{source}: {name} must be a number, got {value!r}") from exc
    if not np.isfinite(number):
        raise TrainingConfigError(f"{source}: {name} must be finite, got {value!r}")
    return number


def _check_status(raw: dict, source: str) -> None:
    """Reject any config claiming a tuned status without recorded provenance."""
    status = raw.get("_status")
    if status is None:
        raise TrainingConfigError(
            f"{source}: every config must declare '_status'. Use "
            f"{_ALLOWED_STATUS!r} until real tuning provenance exists."
        )
    if status in _TUNED_STATUSES and not raw.get("_tuning_provenance"):
        raise TrainingConfigError(
            f"{source}: declares _status={status!r} without a '_tuning_provenance' record. "
            "Only 'engineering_default' may be claimed without recorded tuning evidence."
        )
    if status != _ALLOWED_STATUS and status not in _TUNED_STATUSES:
        raise TrainingConfigError(f"{source}: unrecognized _status {status!r}")


def _check_schema(raw: dict, expected: str, source: str) -> None:
    declared = str(_require(raw, "schema_version", source))
    if declared != expected:
        raise TrainingConfigError(
            f"{source}: schema_version {declared!r} does not match the expected {expected!r}"
        )


def _hidden_layers(value, name: str, source: str) -> List[int]:
    if not isinstance(value, (list, tuple)) or not value:
        raise TrainingConfigError(f"{source}: {name} must be a non-empty list of layer widths")
    layers = []
    for i, width in enumerate(value):
        layers.append(_positive_int(width, f"{name}[{i}]", source))
    return layers


def _resolve(path_or_name: Union[str, Path], base_dir: Optional[Path]) -> Path:
    """Resolve a config reference: absolute, relative to the referring file, or ``configs/``."""
    path = Path(path_or_name)
    if path.is_absolute():
        return path
    if base_dir is not None and (base_dir / path).is_file():
        return base_dir / path
    if path.parent != Path("."):
        return path
    return config_path(str(path))


# ---------------------------------------------------------------------------------------
# PPO block
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PPOConfig:
    """Validated PPO hyperparameters and network shape.

    ``observation_dim``/``action_dim`` are pinned to the locked constants so a config can never
    silently describe a policy whose weights would be meaningless against this environment.
    """

    learning_rate: float
    n_steps: int
    batch_size: int
    n_epochs: int
    gamma: float
    gae_lambda: float
    clip_range: float
    clip_range_vf: Optional[float]
    ent_coef: float
    vf_coef: float
    max_grad_norm: float
    target_kl: Optional[float]
    normalize_advantage: bool
    use_sde: bool
    policy_class: str
    actor_hidden_layers: List[int]
    critic_hidden_layers: List[int]
    activation: str
    ortho_init: bool
    log_std_init: float
    seed: int
    device: str
    observation_dim: int
    action_dim: int
    source_name: str
    config_hash: str

    def as_dict(self) -> dict:
        return {
            "learning_rate": self.learning_rate,
            "n_steps": self.n_steps,
            "batch_size": self.batch_size,
            "n_epochs": self.n_epochs,
            "gamma": self.gamma,
            "gae_lambda": self.gae_lambda,
            "clip_range": self.clip_range,
            "clip_range_vf": self.clip_range_vf,
            "ent_coef": self.ent_coef,
            "vf_coef": self.vf_coef,
            "max_grad_norm": self.max_grad_norm,
            "target_kl": self.target_kl,
            "normalize_advantage": self.normalize_advantage,
            "use_sde": self.use_sde,
            "policy_class": self.policy_class,
            "actor_hidden_layers": list(self.actor_hidden_layers),
            "critic_hidden_layers": list(self.critic_hidden_layers),
            "activation": self.activation,
            "ortho_init": self.ortho_init,
            "log_std_init": self.log_std_init,
            "seed": self.seed,
            "device": self.device,
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
        }

    def validate_against_rollout(self, n_envs: int) -> None:
        """The rollout buffer must be an exact multiple of the minibatch size.

        SB3 tolerates a ragged final minibatch with a warning; this project refuses it, because a
        partial minibatch silently changes the effective gradient statistics between configs.
        """
        buffer_size = self.n_steps * int(n_envs)
        if buffer_size < self.batch_size:
            raise TrainingConfigError(
                f"rollout buffer n_steps*n_envs={buffer_size} is smaller than "
                f"batch_size={self.batch_size}"
            )
        if buffer_size % self.batch_size != 0:
            raise TrainingConfigError(
                f"rollout buffer n_steps*n_envs={buffer_size} is not divisible by "
                f"batch_size={self.batch_size}; refusing a ragged final minibatch"
            )


def parse_ppo_block(raw: dict, source: str) -> PPOConfig:
    """Validate an already-loaded PPO block (used for both file and inline definitions)."""
    ppo = dict(_require(raw, "ppo", source))
    policy = dict(_require(raw, "policy", source))

    dims = raw.get("dimensions", {})
    observation_dim = int(dims.get("observation_dim", OBSERVATION_DIM))
    action_dim = int(dims.get("action_dim", ACTION_DIM))
    if observation_dim != OBSERVATION_DIM:
        raise TrainingConfigError(
            f"{source}: observation_dim must be {OBSERVATION_DIM} (locked schema "
            f"{OBSERVATION_SCHEMA_VERSION}), got {observation_dim}"
        )
    if action_dim != ACTION_DIM:
        raise TrainingConfigError(f"{source}: action_dim must be {ACTION_DIM}, got {action_dim}")

    policy_class = str(policy.get("policy_class", "MlpPolicy"))
    if policy_class not in _ALLOWED_POLICY_CLASSES:
        raise TrainingConfigError(
            f"{source}: policy_class must be one of {sorted(_ALLOWED_POLICY_CLASSES)}; recurrent "
            "and multi-agent policies are explicitly out of scope for this method"
        )

    activation = str(policy.get("activation", "tanh")).lower()
    if activation not in _ALLOWED_ACTIVATIONS:
        raise TrainingConfigError(
            f"{source}: activation {activation!r} not in {sorted(_ALLOWED_ACTIVATIONS)}"
        )

    device = str(ppo.get("device", "cpu")).lower()
    if device not in _ALLOWED_DEVICES:
        raise TrainingConfigError(f"{source}: device must be one of {sorted(_ALLOWED_DEVICES)}")

    gamma = _unit_float(_require(ppo, "gamma", source), "gamma", source)
    gae_lambda = _unit_float(_require(ppo, "gae_lambda", source), "gae_lambda", source)

    clip_range_vf = ppo.get("clip_range_vf")
    if clip_range_vf is not None:
        clip_range_vf = _positive_float(clip_range_vf, "clip_range_vf", source)
    target_kl = ppo.get("target_kl")
    if target_kl is not None:
        target_kl = _positive_float(target_kl, "target_kl", source)

    if bool(ppo.get("use_sde", False)):
        raise TrainingConfigError(
            f"{source}: use_sde is not supported -- the residual action is bounded and the "
            "safety filter already gates exploration"
        )

    config = PPOConfig(
        learning_rate=_positive_float(
            _require(ppo, "learning_rate", source), "learning_rate", source
        ),
        n_steps=_positive_int(_require(ppo, "n_steps", source), "n_steps", source),
        batch_size=_positive_int(_require(ppo, "batch_size", source), "batch_size", source),
        n_epochs=_positive_int(_require(ppo, "n_epochs", source), "n_epochs", source),
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=_positive_float(_require(ppo, "clip_range", source), "clip_range", source),
        clip_range_vf=clip_range_vf,
        ent_coef=_non_negative_float(_require(ppo, "ent_coef", source), "ent_coef", source),
        vf_coef=_non_negative_float(_require(ppo, "vf_coef", source), "vf_coef", source),
        max_grad_norm=_positive_float(
            _require(ppo, "max_grad_norm", source), "max_grad_norm", source
        ),
        target_kl=target_kl,
        normalize_advantage=bool(ppo.get("normalize_advantage", True)),
        use_sde=False,
        policy_class=policy_class,
        actor_hidden_layers=_hidden_layers(
            _require(policy, "actor_hidden_layers", source), "actor_hidden_layers", source
        ),
        critic_hidden_layers=_hidden_layers(
            _require(policy, "critic_hidden_layers", source), "critic_hidden_layers", source
        ),
        activation=activation,
        ortho_init=bool(policy.get("ortho_init", True)),
        log_std_init=_finite_float(policy.get("log_std_init", 0.0), "policy.log_std_init", source),
        seed=_non_negative_int(_require(ppo, "seed", source), "seed", source),
        device=device,
        observation_dim=observation_dim,
        action_dim=action_dim,
        source_name=Path(source).name,
        config_hash="",
    )
    payload = config.as_dict()
    return PPOConfig(**{**config.__dict__, "config_hash": sha256_payload(payload)})


def load_ppo_config(name_or_path: Union[str, Path] = "ppo_base.json") -> PPOConfig:
    """Load and validate a standalone PPO block file."""
    path = _resolve(name_or_path, None)
    source = str(path)
    raw = load_json(path)
    _check_status(raw, source)
    _check_schema(raw, PPO_SCHEMA_VERSION, source)
    return parse_ppo_block(raw, source)


# ---------------------------------------------------------------------------------------
# Curriculum
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class StageConfig:
    """One curriculum stage. Budgets and intervals are all *stage-local* timesteps."""

    stage_id: str
    horizon: int
    timestep_budget: int
    initialization_episode_fraction: float
    evaluation_interval_steps: int
    checkpoint_interval_steps: int
    acceptance_gate: Dict[str, Any]
    rollback_policy: str
    max_retries: int

    @property
    def tracking_episode_fraction(self) -> float:
        return 1.0 - self.initialization_episode_fraction

    def as_dict(self) -> dict:
        return {
            "stage_id": self.stage_id,
            "horizon": self.horizon,
            "timestep_budget": self.timestep_budget,
            "initialization_episode_fraction": self.initialization_episode_fraction,
            "tracking_episode_fraction": self.tracking_episode_fraction,
            "evaluation_interval_steps": self.evaluation_interval_steps,
            "checkpoint_interval_steps": self.checkpoint_interval_steps,
            "acceptance_gate": dict(self.acceptance_gate),
            "rollback_policy": self.rollback_policy,
            "max_retries": self.max_retries,
        }


@dataclass(frozen=True)
class CurriculumConfig:
    """An ordered list of stages plus the hash that ties a resume to the same ladder."""

    stages: Tuple[StageConfig, ...]
    source_name: str
    config_hash: str

    def __len__(self) -> int:
        return len(self.stages)

    def stage(self, index: int) -> StageConfig:
        if not 0 <= index < len(self.stages):
            raise TrainingConfigError(
                f"curriculum stage index {index} out of range (0..{len(self.stages) - 1})"
            )
        return self.stages[index]

    def index_of(self, stage_id: str) -> int:
        for i, stage in enumerate(self.stages):
            if stage.stage_id == stage_id:
                return i
        raise TrainingConfigError(f"unknown curriculum stage_id {stage_id!r}")

    def total_budget(self) -> int:
        return sum(stage.timestep_budget for stage in self.stages)

    def as_dict(self) -> dict:
        return {"stages": [stage.as_dict() for stage in self.stages]}


_GATE_KEYS = (
    "min_evaluations",
    "max_degradation_rate",
    "min_standard_success_rate",
    "max_safety_fallback_rate",
    "require_finite_metrics",
)


def _parse_gate(raw: dict, source: str) -> Dict[str, Any]:
    gate = dict(raw)
    missing = [key for key in _GATE_KEYS if key not in gate]
    if missing:
        raise TrainingConfigError(f"{source}: acceptance_gate is missing {missing}")
    return {
        "min_evaluations": _positive_int(gate["min_evaluations"], "min_evaluations", source),
        "max_degradation_rate": _unit_float(
            gate["max_degradation_rate"], "max_degradation_rate", source
        ),
        "min_standard_success_rate": _unit_float(
            gate["min_standard_success_rate"], "min_standard_success_rate", source
        ),
        "max_safety_fallback_rate": _unit_float(
            gate["max_safety_fallback_rate"], "max_safety_fallback_rate", source
        ),
        "require_finite_metrics": bool(gate["require_finite_metrics"]),
    }


def parse_curriculum_block(raw: dict, source: str) -> CurriculumConfig:
    """Validate an already-loaded curriculum block (file or inline)."""
    stages_raw = _require(raw, "stages", source)
    if not isinstance(stages_raw, list) or not stages_raw:
        raise TrainingConfigError(f"{source}: stages must be a non-empty list")

    stages: List[StageConfig] = []
    seen_ids = set()
    previous_horizon = 0
    for i, entry in enumerate(stages_raw):
        where = f"{source}:stages[{i}]"
        stage_id = str(_require(entry, "stage_id", where))
        if stage_id in seen_ids:
            raise TrainingConfigError(f"{where}: duplicate stage_id {stage_id!r}")
        seen_ids.add(stage_id)

        horizon = _positive_int(_require(entry, "horizon", where), "horizon", where)
        if horizon not in CURRICULUM_HORIZONS:
            raise TrainingConfigError(
                f"{where}: horizon {horizon} is not on the locked ladder {list(CURRICULUM_HORIZONS)}"
            )
        if horizon <= previous_horizon:
            raise TrainingConfigError(
                f"{where}: horizons must strictly increase along the curriculum "
                f"(got {horizon} after {previous_horizon})"
            )
        previous_horizon = horizon

        stages.append(
            StageConfig(
                stage_id=stage_id,
                horizon=horizon,
                timestep_budget=_positive_int(
                    _require(entry, "timestep_budget", where), "timestep_budget", where
                ),
                initialization_episode_fraction=_unit_float(
                    _require(entry, "initialization_episode_fraction", where),
                    "initialization_episode_fraction",
                    where,
                ),
                evaluation_interval_steps=_positive_int(
                    _require(entry, "evaluation_interval_steps", where),
                    "evaluation_interval_steps",
                    where,
                ),
                checkpoint_interval_steps=_positive_int(
                    _require(entry, "checkpoint_interval_steps", where),
                    "checkpoint_interval_steps",
                    where,
                ),
                acceptance_gate=_parse_gate(_require(entry, "acceptance_gate", where), where),
                rollback_policy=str(_require(entry, "rollback_policy", where)),
                max_retries=_non_negative_int(entry.get("max_retries", 0), "max_retries", where),
            )
        )
        if stages[-1].rollback_policy not in _ALLOWED_ROLLBACK:
            raise TrainingConfigError(
                f"{where}: rollback_policy must be one of {sorted(_ALLOWED_ROLLBACK)}"
            )

    config = CurriculumConfig(
        stages=tuple(stages), source_name=Path(source).name, config_hash=""
    )
    return CurriculumConfig(
        stages=config.stages,
        source_name=config.source_name,
        config_hash=sha256_payload(config.as_dict()),
    )


def load_curriculum_config(name_or_path: Union[str, Path] = "curriculum.json") -> CurriculumConfig:
    """Load and validate a standalone curriculum file."""
    path = _resolve(name_or_path, None)
    source = str(path)
    raw = load_json(path)
    _check_status(raw, source)
    _check_schema(raw, CURRICULUM_SCHEMA_VERSION, source)
    return parse_curriculum_block(raw, source)


# ---------------------------------------------------------------------------------------
# Training config
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SamplerConfig:
    """Development-split episode sampling policy."""

    initialization_episode_fraction: float
    horizon: int
    max_burn_in_waypoints: int
    trajectory_limit: Optional[int]
    trial_limit: Optional[int]
    balance_difficulties: bool
    max_episode_failures: int

    @property
    def tracking_episode_fraction(self) -> float:
        return 1.0 - self.initialization_episode_fraction

    def as_dict(self) -> dict:
        return {
            "initialization_episode_fraction": self.initialization_episode_fraction,
            "tracking_episode_fraction": self.tracking_episode_fraction,
            "horizon": self.horizon,
            "max_burn_in_waypoints": self.max_burn_in_waypoints,
            "trajectory_limit": self.trajectory_limit,
            "trial_limit": self.trial_limit,
            "balance_difficulties": self.balance_difficulties,
            "max_episode_failures": self.max_episode_failures,
        }


@dataclass(frozen=True)
class NormalizationConfig:
    """Observation-normalization policy. ``exclude_indices`` are passed through untouched."""

    enabled: bool
    clip_range: float
    epsilon: float
    exclude_indices: Tuple[int, ...]

    def as_dict(self) -> dict:
        return {
            "enabled": self.enabled,
            "clip_range": self.clip_range,
            "epsilon": self.epsilon,
            "exclude_indices": list(self.exclude_indices),
        }


@dataclass(frozen=True)
class EvaluationConfig:
    """Deterministic in-training development evaluation."""

    enabled: bool
    num_episodes: int
    horizon: int
    deterministic: bool
    seed: int
    initialization_episode_fraction: float

    def as_dict(self) -> dict:
        return {
            "enabled": self.enabled,
            "num_episodes": self.num_episodes,
            "horizon": self.horizon,
            "deterministic": self.deterministic,
            "seed": self.seed,
            "initialization_episode_fraction": self.initialization_episode_fraction,
        }


@dataclass(frozen=True)
class TrainingConfig:
    """A fully validated training run definition."""

    env_config_name: str
    split: str
    n_envs: int
    total_timesteps: int
    seed: int
    device: str
    ppo: PPOConfig
    curriculum: CurriculumConfig
    sampler: SamplerConfig
    normalization: NormalizationConfig
    evaluation: EvaluationConfig
    checkpoint_interval_steps: int
    checkpoint_keep_last: int
    log_step_records: bool
    source_path: str
    source_name: str
    config_hash: str

    def as_dict(self) -> dict:
        return {
            "schema_version": TRAIN_SCHEMA_VERSION,
            "env_config": self.env_config_name,
            "split": self.split,
            "n_envs": self.n_envs,
            "total_timesteps": self.total_timesteps,
            "seed": self.seed,
            "device": self.device,
            "ppo": self.ppo.as_dict(),
            "curriculum": self.curriculum.as_dict(),
            "sampler": self.sampler.as_dict(),
            "normalization": self.normalization.as_dict(),
            "evaluation": self.evaluation.as_dict(),
            "checkpoint_interval_steps": self.checkpoint_interval_steps,
            "checkpoint_keep_last": self.checkpoint_keep_last,
            "log_step_records": self.log_step_records,
        }


def _parse_exclude_indices(value, source: str) -> Tuple[int, ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        raise TrainingConfigError(f"{source}: normalization.exclude_indices must be a list")
    indices = []
    for entry in value:
        index = int(entry)
        if not 0 <= index < OBSERVATION_DIM:
            raise TrainingConfigError(
                f"{source}: normalization.exclude_indices entry {index} is outside "
                f"0..{OBSERVATION_DIM - 1}"
            )
        indices.append(index)
    return tuple(sorted(set(indices)))


def _optional_limit(value, name: str, source: str) -> Optional[int]:
    if value is None:
        return None
    return _positive_int(value, name, source)


def load_training_config(
    name_or_path: Union[str, Path] = "train.json",
    *,
    overrides: Optional[dict] = None,
) -> TrainingConfig:
    """Load, validate and resolve a training config, applying CLI ``overrides`` last.

    Recognized override keys (all optional, all ``None``-tolerant): ``seed``, ``device``,
    ``total_timesteps``, ``horizon``, ``trajectory_limit``, ``trial_limit``, ``n_envs``.
    An override for ``horizon`` restricts the curriculum to the single matching stage, so
    ``--horizon 8`` really means "run stage h8 only", not "run the ladder with a patched
    horizon".
    """
    # A CLI that did not pass a flag hands us ``None``; that means "leave the file value alone",
    # not "set this to null". Dropping them here keeps every lookup below a plain ``.get``.
    overrides = {key: value for key, value in (overrides or {}).items() if value is not None}
    path = _resolve(name_or_path, None)
    source = str(path)
    raw = load_json(path)
    _check_status(raw, source)
    _check_schema(raw, TRAIN_SCHEMA_VERSION, source)
    base_dir = path.parent

    # ---- PPO block: inline or referenced -------------------------------------------
    if "ppo" in raw:
        ppo = parse_ppo_block(raw, source)
    else:
        ppo_ref = _require(raw, "ppo_config", source)
        ppo = load_ppo_config(_resolve(ppo_ref, base_dir))

    # ---- curriculum: inline or referenced ------------------------------------------
    if "curriculum" in raw:
        curriculum = parse_curriculum_block(raw["curriculum"], f"{source}:curriculum")
    else:
        curriculum_ref = _require(raw, "curriculum_config", source)
        curriculum = load_curriculum_config(_resolve(curriculum_ref, base_dir))

    # ---- run block -------------------------------------------------------------------
    run = dict(_require(raw, "run", source))
    split = str(run.get("split", SPLIT_DEVELOPMENT))
    if split != SPLIT_DEVELOPMENT:
        raise TrainingConfigError(
            f"{source}: run.split must be {SPLIT_DEVELOPMENT!r}; training may never read "
            f"validation or frozen_test (got {split!r})"
        )
    n_envs = _positive_int(
        overrides.get("n_envs") or run.get("n_envs", 1), "run.n_envs", source
    )
    seed = _non_negative_int(
        overrides.get("seed") if overrides.get("seed") is not None else _require(run, "seed", source),
        "run.seed",
        source,
    )
    device = str(overrides.get("device") or run.get("device", ppo.device)).lower()
    if device not in _ALLOWED_DEVICES:
        raise TrainingConfigError(f"{source}: run.device must be one of {sorted(_ALLOWED_DEVICES)}")

    # ---- sampler ----------------------------------------------------------------------
    sampler_raw = dict(_require(raw, "sampler", source))
    horizon_override = overrides.get("horizon")
    if horizon_override is not None:
        horizon_override = _positive_int(horizon_override, "--horizon", source)
        matching = [s for s in curriculum.stages if s.horizon == horizon_override]
        if not matching:
            raise TrainingConfigError(
                f"--horizon {horizon_override} does not match any stage in curriculum "
                f"{curriculum.source_name} "
                f"(available: {[s.horizon for s in curriculum.stages]})"
            )
        curriculum = CurriculumConfig(
            stages=tuple(matching),
            source_name=curriculum.source_name,
            config_hash=sha256_payload({"stages": [s.as_dict() for s in matching]}),
        )

    sampler = SamplerConfig(
        initialization_episode_fraction=_unit_float(
            _require(sampler_raw, "initialization_episode_fraction", source),
            "sampler.initialization_episode_fraction",
            source,
        ),
        horizon=_positive_int(
            horizon_override or curriculum.stages[0].horizon, "sampler.horizon", source
        ),
        max_burn_in_waypoints=_non_negative_int(
            _require(sampler_raw, "max_burn_in_waypoints", source),
            "sampler.max_burn_in_waypoints",
            source,
        ),
        trajectory_limit=_optional_limit(
            overrides.get("trajectory_limit", sampler_raw.get("trajectory_limit")),
            "sampler.trajectory_limit",
            source,
        ),
        trial_limit=_optional_limit(
            overrides.get("trial_limit", sampler_raw.get("trial_limit")),
            "sampler.trial_limit",
            source,
        ),
        balance_difficulties=bool(sampler_raw.get("balance_difficulties", True)),
        max_episode_failures=_non_negative_int(
            sampler_raw.get("max_episode_failures", 32), "sampler.max_episode_failures", source
        ),
    )

    # ---- normalization ------------------------------------------------------------------
    normalization_raw = dict(_require(raw, "normalization", source))
    normalization = NormalizationConfig(
        enabled=bool(normalization_raw.get("enabled", True)),
        clip_range=_positive_float(
            _require(normalization_raw, "clip_range", source), "normalization.clip_range", source
        ),
        epsilon=_positive_float(
            _require(normalization_raw, "epsilon", source), "normalization.epsilon", source
        ),
        exclude_indices=_parse_exclude_indices(
            normalization_raw.get("exclude_indices"), source
        ),
    )

    # ---- evaluation ----------------------------------------------------------------------
    evaluation_raw = dict(_require(raw, "evaluation", source))
    evaluation = EvaluationConfig(
        enabled=bool(evaluation_raw.get("enabled", True)),
        num_episodes=_positive_int(
            _require(evaluation_raw, "num_episodes", source), "evaluation.num_episodes", source
        ),
        horizon=_positive_int(
            evaluation_raw.get("horizon", sampler.horizon), "evaluation.horizon", source
        ),
        deterministic=bool(evaluation_raw.get("deterministic", True)),
        seed=_non_negative_int(
            evaluation_raw.get("seed", seed + 1), "evaluation.seed", source
        ),
        initialization_episode_fraction=_unit_float(
            evaluation_raw.get(
                "initialization_episode_fraction", sampler.initialization_episode_fraction
            ),
            "evaluation.initialization_episode_fraction",
            source,
        ),
    )
    if not evaluation.deterministic:
        raise TrainingConfigError(
            f"{source}: evaluation.deterministic must be true -- a stochastic in-training "
            "evaluation cannot be compared across checkpoints"
        )

    # ---- checkpointing / logging ------------------------------------------------------------
    checkpoint_raw = dict(_require(raw, "checkpoint", source))
    checkpoint_interval = _positive_int(
        _require(checkpoint_raw, "interval_steps", source), "checkpoint.interval_steps", source
    )
    # 0 means "keep every checkpoint"; anything positive prunes the oldest as they accumulate.
    checkpoint_keep_last = _non_negative_int(
        checkpoint_raw.get("keep_last", 0), "checkpoint.keep_last", source
    )
    logging_raw = dict(raw.get("logging", {}))

    total_timesteps = _positive_int(
        overrides.get("total_timesteps")
        if overrides.get("total_timesteps") is not None
        else _require(run, "total_timesteps", source),
        "run.total_timesteps",
        source,
    )

    ppo.validate_against_rollout(n_envs)

    config = TrainingConfig(
        env_config_name=str(_require(raw, "env_config", source)),
        split=split,
        n_envs=n_envs,
        total_timesteps=total_timesteps,
        seed=seed,
        device=device,
        ppo=ppo,
        curriculum=curriculum,
        sampler=sampler,
        normalization=normalization,
        evaluation=evaluation,
        checkpoint_interval_steps=checkpoint_interval,
        checkpoint_keep_last=checkpoint_keep_last,
        log_step_records=bool(logging_raw.get("log_step_records", True)),
        source_path=source,
        source_name=path.name,
        config_hash="",
    )
    return TrainingConfig(
        **{**config.__dict__, "config_hash": sha256_payload(config.as_dict())}
    )


def assert_action_scales_consistent(action_config) -> None:
    """Re-assert the locked ``beta_init > beta_track`` invariant at training-run assembly time.

    ``srpdik.config.load_action_config`` already enforces it; repeating the check here means a
    training run cannot be assembled from an action config that was loaded through some other
    path.
    """
    beta_init = action_config.beta_for(MODE_INITIALIZATION)
    beta_track = action_config.beta_for(MODE_TRACKING)
    if not beta_init > beta_track:
        raise TrainingConfigError(
            f"locked invariant violated: beta_init ({beta_init}) must be > beta_track "
            f"({beta_track})"
        )
