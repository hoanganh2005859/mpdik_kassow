"""Config loading and validation for MPDIK-PPO-DLS.

Fail-closed, mirroring the style of ``srpdik.config`` (the SR-PPO loader): a missing key or an
out-of-range value raises ``SRPDIKConfigError`` rather than being silently defaulted. This module
is entirely separate from ``srpdik.config`` -- it never imports the 62-D/residual dataclasses, so
an MPDIK config can never be accidentally validated against the SR-PPO schema or vice versa.

Every MPDIK config file declares ``"method": "MPDIK-PPO-DLS"``; a file missing that marker (e.g.
an SR-PPO config passed by mistake) is rejected before any of its values are read.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Union

import numpy as np

from srpdik.exceptions import SRPDIKConfigError
from srpdik.mpdik_constants import (
    ACTION_DIM,
    ACTION_HIGH,
    ACTION_LOW,
    DEFAULT_INCOMPLETE_TCR,
    DEFAULT_MAX_MPDIK_STEPS_PER_TARGET,
    DISTANCE_ERROR_NORMALIZATION_M,
    DISTANCE_ERROR_THRESHOLD_M,
    KNOWN_RECOVERY_POLICIES,
    METHOD_NAME,
    NUM_JOINTS,
    OBSERVATION_DIM,
    OBSERVATION_SCHEMA_VERSION,
    ORIENTATION_ERROR_NORMALIZATION,
    ORIENTATION_ERROR_THRESHOLD_DEG,
    RECOVERY_POLICY_LAST_SUCCESSFUL_THEN_TRIAL_INITIAL,
)
from srpdik.paths import config_path
from srpdik.utils.checksum import sha256_payload
from srpdik.utils.json_io import load_json

_ALLOWED_STATUS = "engineering_default"
_TUNED_STATUSES = {"tuned", "optimal", "validated", "locked"}
_ALLOWED_ACTIVATIONS = {"tanh", "relu", "elu", "gelu"}
_ALLOWED_POLICY_CLASSES = {"MlpPolicy"}
_ALLOWED_DEVICES = {"cpu", "cuda", "auto"}


def _require(config: dict, key: str, source: str):
    if key not in config:
        raise SRPDIKConfigError(f"{source}: missing required key {key!r}")
    return config[key]


def _positive(value, name: str, source: str) -> float:
    number = float(value)
    if not np.isfinite(number) or number <= 0.0:
        raise SRPDIKConfigError(f"{source}: {name} must be finite and > 0, got {value!r}")
    return number


def _non_negative(value, name: str, source: str) -> float:
    number = float(value)
    if not np.isfinite(number) or number < 0.0:
        raise SRPDIKConfigError(f"{source}: {name} must be finite and >= 0, got {value!r}")
    return number


def _positive_int(value, name: str, source: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise SRPDIKConfigError(f"{source}: {name} must be a positive integer, got {value!r}")
    return int(value)


def _check_status(config: dict, source: str) -> None:
    status = config.get("_status")
    if status is None:
        return
    if status in _TUNED_STATUSES and not config.get("_tuning_provenance"):
        raise SRPDIKConfigError(
            f"{source}: declares _status={status!r} without a '_tuning_provenance' record."
        )
    if status != _ALLOWED_STATUS and status not in _TUNED_STATUSES:
        raise SRPDIKConfigError(f"{source}: unrecognized _status {status!r}")


def _check_method(config: dict, source: str) -> None:
    declared = config.get("method")
    if declared != METHOD_NAME:
        raise SRPDIKConfigError(
            f"{source}: 'method' must be {METHOD_NAME!r} (this loader refuses to read a config "
            f"that is not explicitly marked as MPDIK, e.g. a legacy SR-PPO-DLS config); got "
            f"{declared!r}"
        )


def _resolve(path_or_name: Union[str, Path]) -> Path:
    path = Path(path_or_name)
    if path.is_absolute() or path.parent != Path("."):
        return path
    return config_path(str(path))


# ---------------------------------------------------------------------------------------
# Observation
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MPDIKObservationConfig:
    schema_version: str
    distance_error_scale_m: float
    orientation_error_scale: float
    max_target_step: int
    config_hash: str


def load_mpdik_observation_config(
    path: Optional[Union[str, Path]] = None,
) -> MPDIKObservationConfig:
    source_path = _resolve(path or "mpdik_observation_18d.json")
    source = str(source_path)
    raw = load_json(source_path)
    _check_status(raw, source)
    _check_method(raw, source)

    dim = int(_require(raw, "observation_dim", source))
    if dim != OBSERVATION_DIM:
        raise SRPDIKConfigError(f"{source}: observation_dim must be {OBSERVATION_DIM}, got {dim}")
    schema_version = str(_require(raw, "schema_version", source))
    if schema_version != OBSERVATION_SCHEMA_VERSION:
        raise SRPDIKConfigError(
            f"{source}: schema_version {schema_version!r} != {OBSERVATION_SCHEMA_VERSION!r}"
        )

    from srpdik.features.mpdik_observation import OBSERVATION_FIELDS

    declared = _require(raw, "field_order", source)
    if len(declared) != len(OBSERVATION_FIELDS):
        raise SRPDIKConfigError(
            f"{source}: field_order has {len(declared)} entries, expected {len(OBSERVATION_FIELDS)}"
        )
    for entry, (name, start, stop) in zip(declared, OBSERVATION_FIELDS):
        if entry["name"] != name or entry["slice"] != f"{start}:{stop}":
            raise SRPDIKConfigError(
                f"{source}: field_order entry {entry} does not match the locked layout "
                f"({name} at {start}:{stop})"
            )

    normalization = dict(_require(raw, "normalization", source))
    distance_scale = _positive(
        _require(normalization, "distance_error_scale_m", source), "distance_error_scale_m", source
    )
    orientation_scale = _positive(
        _require(normalization, "orientation_error_scale", source), "orientation_error_scale", source
    )
    max_target_step = _positive_int(
        _require(raw, "max_target_step", source), "max_target_step", source
    )

    return MPDIKObservationConfig(
        schema_version=schema_version,
        distance_error_scale_m=distance_scale,
        orientation_error_scale=orientation_scale,
        max_target_step=max_target_step,
        config_hash=sha256_payload(
            {
                "schema": schema_version,
                "de_scale": distance_scale,
                "oe_scale": orientation_scale,
                "max_step": max_target_step,
            }
        ),
    )


# ---------------------------------------------------------------------------------------
# Action
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MPDIKActionConfig:
    action_dim: int
    action_low: float
    action_high: float
    config_hash: str


def load_mpdik_action_config(path: Optional[Union[str, Path]] = None) -> MPDIKActionConfig:
    source_path = _resolve(path or "mpdik_action_absolute.json")
    source = str(source_path)
    raw = load_json(source_path)
    _check_status(raw, source)
    _check_method(raw, source)

    action_dim = int(_require(raw, "action_dim", source))
    if action_dim != ACTION_DIM:
        raise SRPDIKConfigError(f"{source}: action_dim must be {ACTION_DIM}, got {action_dim}")
    action_low = float(_require(raw, "action_low", source))
    action_high = float(_require(raw, "action_high", source))
    if not (action_low == ACTION_LOW and action_high == ACTION_HIGH):
        raise SRPDIKConfigError(f"{source}: action range is locked to [{ACTION_LOW}, {ACTION_HIGH}]")
    mapping = str(_require(raw, "mapping", source))
    if mapping != "absolute_joint_target":
        raise SRPDIKConfigError(
            f"{source}: mapping must be 'absolute_joint_target' (residual mapping is not a valid "
            f"MPDIK action semantic); got {mapping!r}"
        )

    return MPDIKActionConfig(
        action_dim=action_dim,
        action_low=action_low,
        action_high=action_high,
        config_hash=sha256_payload({"dim": action_dim, "low": action_low, "high": action_high}),
    )


# ---------------------------------------------------------------------------------------
# Reward
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MPDIKRewardConfig:
    distance_error_threshold_m: float
    orientation_error_threshold_deg: float
    incomplete_tcr: float
    max_mpdik_steps_per_target: int
    timeout_reward: float
    config_hash: str


def load_mpdik_reward_config(path: Optional[Union[str, Path]] = None) -> MPDIKRewardConfig:
    source_path = _resolve(path or "mpdik_reward_paper.json")
    source = str(source_path)
    raw = load_json(source_path)
    _check_status(raw, source)
    _check_method(raw, source)

    det = _positive(
        _require(raw, "distance_error_threshold_m", source), "distance_error_threshold_m", source
    )
    if det != DISTANCE_ERROR_THRESHOLD_M:
        raise SRPDIKConfigError(
            f"{source}: distance_error_threshold_m is locked to {DISTANCE_ERROR_THRESHOLD_M}, got {det}"
        )
    oet_deg = _positive(
        _require(raw, "orientation_error_threshold_deg", source),
        "orientation_error_threshold_deg",
        source,
    )
    if oet_deg != ORIENTATION_ERROR_THRESHOLD_DEG:
        raise SRPDIKConfigError(
            f"{source}: orientation_error_threshold_deg is locked to "
            f"{ORIENTATION_ERROR_THRESHOLD_DEG}, got {oet_deg}"
        )

    incomplete_tcr = float(_require(raw, "incomplete_tcr", source))
    if incomplete_tcr not in (-0.003, -0.0015):
        raise SRPDIKConfigError(
            f"{source}: incomplete_tcr must be -0.003 (paper default) or -0.0015 (documented "
            f"ablation), got {incomplete_tcr}"
        )
    max_steps = _positive_int(
        _require(raw, "max_mpdik_steps_per_target", source), "max_mpdik_steps_per_target", source
    )
    timeout_reward = float(_require(raw, "timeout_reward", source))
    if timeout_reward != -3.0:
        raise SRPDIKConfigError(f"{source}: timeout_reward is locked to -3.0, got {timeout_reward}")

    return MPDIKRewardConfig(
        distance_error_threshold_m=det,
        orientation_error_threshold_deg=oet_deg,
        incomplete_tcr=incomplete_tcr,
        max_mpdik_steps_per_target=max_steps,
        timeout_reward=timeout_reward,
        config_hash=sha256_payload(
            {
                "det": det,
                "oet_deg": oet_deg,
                "incomplete_tcr": incomplete_tcr,
                "max_steps": max_steps,
                "timeout_reward": timeout_reward,
            }
        ),
    )


# ---------------------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------------------

_VALID_TASK_MODES = {"point_ik", "trajectory"}


@dataclass(frozen=True)
class MPDIKEnvConfig:
    task_mode: str
    split: str
    training_mode: bool
    trajectory_horizon: int
    recovery_policy: str
    config_hash: str


def load_mpdik_env_config(path: Optional[Union[str, Path]] = None) -> MPDIKEnvConfig:
    source_path = _resolve(path or "mpdik_env.json")
    source = str(source_path)
    raw = load_json(source_path)
    _check_status(raw, source)
    _check_method(raw, source)

    task_mode = str(_require(raw, "task_mode", source))
    if task_mode not in _VALID_TASK_MODES:
        raise SRPDIKConfigError(f"{source}: task_mode must be one of {sorted(_VALID_TASK_MODES)}")
    split = str(_require(raw, "split", source))
    training_mode = bool(_require(raw, "training_mode", source))
    trajectory_horizon = _positive_int(
        raw.get("trajectory_horizon", 400), "trajectory_horizon", source
    )
    recovery_policy = str(
        raw.get("recovery_policy", RECOVERY_POLICY_LAST_SUCCESSFUL_THEN_TRIAL_INITIAL)
    )
    if recovery_policy not in KNOWN_RECOVERY_POLICIES:
        raise SRPDIKConfigError(
            f"{source}: recovery_policy must be one of {sorted(KNOWN_RECOVERY_POLICIES)}"
        )

    return MPDIKEnvConfig(
        task_mode=task_mode,
        split=split,
        training_mode=training_mode,
        trajectory_horizon=trajectory_horizon,
        recovery_policy=recovery_policy,
        config_hash=sha256_payload(
            {
                "task_mode": task_mode,
                "split": split,
                "training_mode": training_mode,
                "horizon": trajectory_horizon,
                "recovery_policy": recovery_policy,
            }
        ),
    )


# ---------------------------------------------------------------------------------------
# PPO
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MPDIKPPOConfig:
    """Validated PPO hyperparameters, pinned to the 18-D/7-D MPDIK spaces."""

    learning_rate: float
    n_steps: int
    batch_size: int
    n_epochs: int
    gamma: float
    gae_lambda: float
    clip_range: float
    ent_coef: float
    actor_hidden_layers: List[int]
    critic_hidden_layers: List[int]
    activation: str
    policy_class: str
    device: str
    n_envs: int
    seed: int
    total_timesteps_requested: int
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
            "ent_coef": self.ent_coef,
            "actor_hidden_layers": list(self.actor_hidden_layers),
            "critic_hidden_layers": list(self.critic_hidden_layers),
            "activation": self.activation,
            "policy_class": self.policy_class,
            "device": self.device,
            "n_envs": self.n_envs,
            "seed": self.seed,
            "total_timesteps_requested": self.total_timesteps_requested,
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
        }

    def validate_against_rollout(self, n_envs: int) -> None:
        buffer_size = self.n_steps * int(n_envs)
        if buffer_size < self.batch_size:
            raise SRPDIKConfigError(
                f"rollout buffer n_steps*n_envs={buffer_size} is smaller than batch_size={self.batch_size}"
            )
        if buffer_size % self.batch_size != 0:
            raise SRPDIKConfigError(
                f"rollout buffer n_steps*n_envs={buffer_size} is not divisible by "
                f"batch_size={self.batch_size}; refusing a ragged final minibatch"
            )


def _hidden_layers(value, name: str, source: str) -> List[int]:
    if not isinstance(value, (list, tuple)) or not value:
        raise SRPDIKConfigError(f"{source}: {name} must be a non-empty list of layer widths")
    return [_positive_int(width, f"{name}[{i}]", source) for i, width in enumerate(value)]


def load_mpdik_ppo_config(path: Optional[Union[str, Path]] = None) -> MPDIKPPOConfig:
    source_path = _resolve(path or "mpdik_ppo_paper.json")
    source = str(source_path)
    raw = load_json(source_path)
    _check_status(raw, source)
    _check_method(raw, source)

    ppo = dict(_require(raw, "ppo", source))
    policy = dict(_require(raw, "policy", source))

    observation_dim = int(raw.get("dimensions", {}).get("observation_dim", OBSERVATION_DIM))
    action_dim = int(raw.get("dimensions", {}).get("action_dim", ACTION_DIM))
    if observation_dim != OBSERVATION_DIM:
        raise SRPDIKConfigError(f"{source}: observation_dim must be {OBSERVATION_DIM}")
    if action_dim != ACTION_DIM:
        raise SRPDIKConfigError(f"{source}: action_dim must be {ACTION_DIM}")

    policy_class = str(policy.get("policy_class", "MlpPolicy"))
    if policy_class not in _ALLOWED_POLICY_CLASSES:
        raise SRPDIKConfigError(f"{source}: policy_class must be one of {sorted(_ALLOWED_POLICY_CLASSES)}")
    activation = str(policy.get("activation", "tanh")).lower()
    if activation not in _ALLOWED_ACTIVATIONS:
        raise SRPDIKConfigError(f"{source}: activation {activation!r} not in {sorted(_ALLOWED_ACTIVATIONS)}")
    device = str(ppo.get("device", "cpu")).lower()
    if device not in _ALLOWED_DEVICES:
        raise SRPDIKConfigError(f"{source}: device must be one of {sorted(_ALLOWED_DEVICES)}")

    n_envs = _positive_int(ppo.get("n_envs", 8), "n_envs", source)
    seed = int(_require(ppo, "seed", source))
    if seed < 0:
        raise SRPDIKConfigError(f"{source}: seed must be >= 0")
    total_timesteps_requested = _positive_int(
        _require(raw, "total_timesteps_requested", source), "total_timesteps_requested", source
    )

    config = MPDIKPPOConfig(
        learning_rate=_positive(_require(ppo, "learning_rate", source), "learning_rate", source),
        n_steps=_positive_int(_require(ppo, "n_steps", source), "n_steps", source),
        batch_size=_positive_int(_require(ppo, "batch_size", source), "batch_size", source),
        n_epochs=_positive_int(_require(ppo, "n_epochs", source), "n_epochs", source),
        gamma=_positive(_require(ppo, "gamma", source), "gamma", source),
        gae_lambda=_positive(_require(ppo, "gae_lambda", source), "gae_lambda", source),
        clip_range=_positive(_require(ppo, "clip_range", source), "clip_range", source),
        ent_coef=_non_negative(_require(ppo, "ent_coef", source), "ent_coef", source),
        actor_hidden_layers=_hidden_layers(
            _require(policy, "actor_hidden_layers", source), "actor_hidden_layers", source
        ),
        critic_hidden_layers=_hidden_layers(
            _require(policy, "critic_hidden_layers", source), "critic_hidden_layers", source
        ),
        activation=activation,
        policy_class=policy_class,
        device=device,
        n_envs=n_envs,
        seed=seed,
        total_timesteps_requested=total_timesteps_requested,
        observation_dim=observation_dim,
        action_dim=action_dim,
        source_name=Path(source).name,
        config_hash="",
    )
    config.validate_against_rollout(n_envs)
    payload = config.as_dict()
    return MPDIKPPOConfig(**{**config.__dict__, "config_hash": sha256_payload(payload)})


@dataclass(frozen=True)
class MPDIKFullConfig:
    """Everything one MPDIK training/evaluation run needs, hashed as one unit."""

    observation: MPDIKObservationConfig
    action: MPDIKActionConfig
    reward: MPDIKRewardConfig
    environment: MPDIKEnvConfig
    ppo: MPDIKPPOConfig
    component_hashes: dict = field(default_factory=dict)


def load_mpdik_full_config(
    *,
    observation_path: Union[str, Path] = "mpdik_observation_18d.json",
    action_path: Union[str, Path] = "mpdik_action_absolute.json",
    reward_path: Union[str, Path] = "mpdik_reward_paper.json",
    env_path: Union[str, Path] = "mpdik_env.json",
    ppo_path: Union[str, Path] = "mpdik_ppo_paper.json",
) -> MPDIKFullConfig:
    observation = load_mpdik_observation_config(observation_path)
    action = load_mpdik_action_config(action_path)
    reward = load_mpdik_reward_config(reward_path)
    environment = load_mpdik_env_config(env_path)
    ppo = load_mpdik_ppo_config(ppo_path)
    return MPDIKFullConfig(
        observation=observation,
        action=action,
        reward=reward,
        environment=environment,
        ppo=ppo,
        component_hashes={
            "observation": observation.config_hash,
            "action": action.config_hash,
            "reward": reward.config_hash,
            "environment": environment.config_hash,
            "ppo": ppo.config_hash,
        },
    )
