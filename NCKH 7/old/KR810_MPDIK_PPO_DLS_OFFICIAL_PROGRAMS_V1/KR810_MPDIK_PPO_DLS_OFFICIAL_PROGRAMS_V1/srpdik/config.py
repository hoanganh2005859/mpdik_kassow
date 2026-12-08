"""Config loading and validation.

Every value a module reads is validated here first: shapes, positivity, mode coverage, and the
one structural constraint the design fixes (``c_degradation > c_rescue``). Loading is
fail-closed -- a config that is missing a key or carries an out-of-range value raises rather
than being silently defaulted.

Tuning status is explicit: every config file declares ``"_status": "engineering_default"`` and
the loader refuses any file that claims a stronger status (e.g. "optimal"/"tuned") without a
recorded tuning provenance, so a bring-up default can never be mistaken for a validated result.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import numpy as np

from srpdik.constants import (
    ACTION_DIM,
    KNOWN_MODES,
    MODE_INITIALIZATION,
    MODE_TRACKING,
    NUM_JOINTS,
    OBSERVATION_DIM,
    OBSERVATION_SCHEMA_VERSION,
)
from srpdik.exceptions import SRPDIKConfigError
from srpdik.paths import config_path
from srpdik.utils.checksum import sha256_payload
from srpdik.utils.json_io import load_json

#: The only tuning status a config may declare without recorded provenance.
_ALLOWED_STATUS = "engineering_default"
_TUNED_STATUSES = {"tuned", "optimal", "validated", "locked"}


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


def _check_status(config: dict, source: str) -> None:
    status = config.get("_status")
    if status is None:
        return
    if status in _TUNED_STATUSES and not config.get("_tuning_provenance"):
        raise SRPDIKConfigError(
            f"{source}: declares _status={status!r} without a '_tuning_provenance' record. "
            "Only 'engineering_default' may be claimed without recorded tuning evidence."
        )
    if status != _ALLOWED_STATUS and status not in _TUNED_STATUSES:
        raise SRPDIKConfigError(f"{source}: unrecognized _status {status!r}")


def _mode_block(config: dict, key: str, source: str) -> dict:
    block = _require(config, key, source)
    if not isinstance(block, dict):
        raise SRPDIKConfigError(f"{source}: {key} must be an object keyed by mode")
    missing = KNOWN_MODES - set(block)
    if missing:
        raise SRPDIKConfigError(f"{source}: {key} is missing mode(s) {sorted(missing)}")
    return block


# ---------------------------------------------------------------------------------------
# Observation
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ObservationConfig:
    """Validated 62-D observation schema and normalization scales."""

    schema_version: str
    scales: dict
    clip_absolute: float
    config_hash: str

    def scale(self, name: str) -> float:
        return float(self.scales[name])


_REQUIRED_OBSERVATION_SCALES = (
    "position_scale_m",
    "orientation_scale_rad",
    "probe_direction_scale_rad",
    "joint_delta_scale_rad",
    "joint_acceleration_scale_rad",
    "linear_tangent_scale_m",
    "angular_tangent_scale_rad",
    "sigma_min_scale",
    "log_condition_scale",
    "iteration_scale",
    "previous_position_error_scale_m",
    "previous_orientation_error_scale_rad",
)


def load_observation_config(path: Optional[Union[str, Path]] = None) -> ObservationConfig:
    source = str(path or config_path("observation.json"))
    raw = load_json(path or config_path("observation.json"))
    _check_status(raw, source)

    dim = int(_require(raw, "observation_dim", source))
    if dim != OBSERVATION_DIM:
        raise SRPDIKConfigError(
            f"{source}: observation_dim must be {OBSERVATION_DIM} (locked schema), got {dim}"
        )
    schema_version = str(_require(raw, "schema_version", source))
    if schema_version != OBSERVATION_SCHEMA_VERSION:
        raise SRPDIKConfigError(
            f"{source}: schema_version {schema_version!r} does not match the locked "
            f"{OBSERVATION_SCHEMA_VERSION!r}"
        )

    # The declared field order must reproduce the locked slice layout exactly.
    from srpdik.features.observation import OBSERVATION_FIELDS

    declared = _require(raw, "field_order", source)
    if len(declared) != len(OBSERVATION_FIELDS):
        raise SRPDIKConfigError(
            f"{source}: field_order has {len(declared)} entries, expected "
            f"{len(OBSERVATION_FIELDS)}"
        )
    for entry, (name, start, stop) in zip(declared, OBSERVATION_FIELDS):
        if entry["name"] != name or entry["slice"] != f"{start}:{stop}":
            raise SRPDIKConfigError(
                f"{source}: field_order entry {entry} does not match the locked layout "
                f"({name} at {start}:{stop})"
            )

    scales = dict(_require(raw, "normalization", source))
    missing = [key for key in _REQUIRED_OBSERVATION_SCALES if key not in scales]
    if missing:
        raise SRPDIKConfigError(f"{source}: normalization is missing {missing}")
    for key in _REQUIRED_OBSERVATION_SCALES:
        scales[key] = _positive(scales[key], f"normalization.{key}", source)

    clip_absolute = _positive(_require(raw, "clip_absolute", source), "clip_absolute", source)

    return ObservationConfig(
        schema_version=schema_version,
        scales=scales,
        clip_absolute=clip_absolute,
        config_hash=sha256_payload({"scales": scales, "clip": clip_absolute, "v": schema_version}),
    )


# ---------------------------------------------------------------------------------------
# Action
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ActionConfig:
    """Validated dual-scale residual mapping."""

    beta: dict
    per_joint_cap_rad: dict
    action_low: float
    action_high: float
    config_hash: str

    def beta_for(self, mode: str) -> float:
        return float(self.beta[mode])

    def cap_for(self, mode: str) -> np.ndarray:
        return self.per_joint_cap_rad[mode]


def load_action_config(path: Optional[Union[str, Path]] = None) -> ActionConfig:
    source = str(path or config_path("action.json"))
    raw = load_json(path or config_path("action.json"))
    _check_status(raw, source)

    if int(_require(raw, "action_dim", source)) != ACTION_DIM:
        raise SRPDIKConfigError(f"{source}: action_dim must be {ACTION_DIM}")
    action_low = float(_require(raw, "action_low", source))
    action_high = float(_require(raw, "action_high", source))
    if not (action_low == -1.0 and action_high == 1.0):
        raise SRPDIKConfigError(f"{source}: action range is locked to [-1, 1]")

    beta = {
        MODE_INITIALIZATION: _positive(
            _require(raw, "beta_init", source), "beta_init", source
        ),
        MODE_TRACKING: _positive(_require(raw, "beta_track", source), "beta_track", source),
    }
    if not beta[MODE_INITIALIZATION] > beta[MODE_TRACKING]:
        raise SRPDIKConfigError(
            f"{source}: beta_init ({beta[MODE_INITIALIZATION]}) must be > beta_track "
            f"({beta[MODE_TRACKING]}). This is the design's starting hypothesis (section 9.2), "
            "not a tuned optimum -- but the configured values must express it."
        )

    caps_raw = _mode_block(raw, "per_joint_cap_rad", source)
    caps = {}
    for mode in KNOWN_MODES:
        cap = np.asarray(caps_raw[mode], dtype=np.float64)
        if cap.shape != (NUM_JOINTS,):
            raise SRPDIKConfigError(
                f"{source}: per_joint_cap_rad[{mode}] must have shape ({NUM_JOINTS},), got "
                f"{cap.shape}"
            )
        if not np.all(np.isfinite(cap)) or np.any(cap <= 0.0):
            raise SRPDIKConfigError(
                f"{source}: per_joint_cap_rad[{mode}] must be finite and strictly positive"
            )
        cap.setflags(write=False)
        caps[mode] = cap

    return ActionConfig(
        beta=beta,
        per_joint_cap_rad=caps,
        action_low=action_low,
        action_high=action_high,
        config_hash=sha256_payload(
            {"beta": beta, "caps": {m: caps[m].tolist() for m in sorted(caps)}}
        ),
    )


# ---------------------------------------------------------------------------------------
# Safety
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SafetyConfig:
    """Validated two-layer safety filter parameters."""

    max_action_norm: float
    max_residual_norm_rad: float
    projection_cap_rad: dict
    hard_margin_floor: float
    margin_degradation_tolerance: float
    pose_score: dict
    tau: dict
    sigma_min_degradation_tolerance: float
    probe_budget_steps: int
    config_hash: str


def load_safety_config(path: Optional[Union[str, Path]] = None) -> SafetyConfig:
    source = str(path or config_path("safety.json"))
    raw = load_json(path or config_path("safety.json"))
    _check_status(raw, source)

    layer1 = _require(raw, "layer1_hard_feasibility", source)
    layer2 = _require(raw, "layer2_probe_gate", source)

    projection_cap_raw = _mode_block(layer1, "projection_cap_rad", f"{source}:layer1")
    projection_cap = {
        mode: _positive(projection_cap_raw[mode], f"projection_cap_rad[{mode}]", source)
        for mode in KNOWN_MODES
    }

    tau_raw = _mode_block(layer2, "tau", f"{source}:layer2")
    tau = {
        mode: _non_negative(tau_raw[mode], f"tau[{mode}]", source) for mode in KNOWN_MODES
    }

    pose_score = dict(_require(layer2, "pose_score", source))
    for key in ("position_scale_m", "orientation_scale_rad"):
        pose_score[key] = _positive(_require(pose_score, key, source), key, source)
    weight_sum = float(pose_score["position_weight"]) + float(pose_score["orientation_weight"])
    if abs(weight_sum - 1.0) > 1e-9:
        raise SRPDIKConfigError(
            f"{source}: pose_score weights must sum to 1 (design eq. 31), got {weight_sum}"
        )

    probe_budget = int(_require(layer2, "probe_budget_steps", source))
    if probe_budget != 1:
        raise SRPDIKConfigError(
            f"{source}: probe_budget_steps is locked to 1 (design section 4.3: the micro-probe "
            f"runs a single update), got {probe_budget}"
        )

    return SafetyConfig(
        max_action_norm=_positive(
            _require(layer1, "max_action_norm", source), "max_action_norm", source
        ),
        max_residual_norm_rad=_positive(
            _require(layer1, "max_residual_norm_rad", source), "max_residual_norm_rad", source
        ),
        projection_cap_rad=projection_cap,
        hard_margin_floor=_non_negative(
            _require(layer1, "hard_margin_floor", source), "hard_margin_floor", source
        ),
        margin_degradation_tolerance=_non_negative(
            _require(layer1, "margin_degradation_tolerance", source),
            "margin_degradation_tolerance",
            source,
        ),
        pose_score=pose_score,
        tau=tau,
        sigma_min_degradation_tolerance=_non_negative(
            _require(layer2, "sigma_min_degradation_tolerance", source),
            "sigma_min_degradation_tolerance",
            source,
        ),
        probe_budget_steps=probe_budget,
        config_hash=sha256_payload({"layer1": layer1, "layer2": layer2}),
    )


# ---------------------------------------------------------------------------------------
# Reward
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RewardConfig:
    """Validated paired, mode-dependent reward coefficients."""

    success_tier: str
    error_scales: dict
    iteration_normalizer: float
    smoothness_scales: dict
    margin_penalty: dict
    modes: dict
    config_hash: str

    def coefficients(self, mode: str) -> dict:
        return self.modes[mode]


_REQUIRED_COEFFICIENTS = (
    "c_rescue",
    "c_degradation",
    "c_error",
    "c_iteration",
    "c_action",
    "c_margin",
    "c_sigma",
    "c_fallback",
    "c_smooth_delta1",
    "c_smooth_delta2",
    "c_smooth_delta3",
)


def load_reward_config(path: Optional[Union[str, Path]] = None) -> RewardConfig:
    source = str(path or config_path("reward.json"))
    raw = load_json(path or config_path("reward.json"))
    _check_status(raw, source)

    success_tier = str(_require(raw, "success_tier", source))
    if success_tier not in {"coarse", "standard", "strict"}:
        raise SRPDIKConfigError(f"{source}: unknown success_tier {success_tier!r}")

    error_scales = dict(_require(raw, "error_scales", source))
    for key in ("position_scale_m", "orientation_scale_rad"):
        error_scales[key] = _positive(_require(error_scales, key, source), key, source)
    weight_sum = float(error_scales["position_weight"]) + float(error_scales["orientation_weight"])
    if abs(weight_sum - 1.0) > 1e-9:
        raise SRPDIKConfigError(f"{source}: error_scales weights must sum to 1, got {weight_sum}")

    smoothness_scales = dict(_require(raw, "smoothness_scales", source))
    for key in ("delta1_scale_rad", "delta2_scale_rad", "delta3_scale_rad"):
        smoothness_scales[key] = _positive(
            _require(smoothness_scales, key, source), key, source
        )

    margin_penalty = dict(_require(raw, "margin_penalty", source))
    for key in ("safe_margin", "safe_sigma_min"):
        margin_penalty[key] = _positive(_require(margin_penalty, key, source), key, source)

    modes_raw = _mode_block(raw, "modes", source)
    modes = {}
    for mode in KNOWN_MODES:
        block = modes_raw[mode]
        missing = [key for key in _REQUIRED_COEFFICIENTS if key not in block]
        if missing:
            raise SRPDIKConfigError(f"{source}: modes.{mode} is missing {missing}")
        coefficients = {
            key: _non_negative(block[key], f"modes.{mode}.{key}", source)
            for key in _REQUIRED_COEFFICIENTS
        }
        # Design section 11.2: do-no-harm outranks rescue in both modes.
        if not coefficients["c_degradation"] > coefficients["c_rescue"]:
            raise SRPDIKConfigError(
                f"{source}: modes.{mode} must satisfy c_degradation > c_rescue "
                f"(got {coefficients['c_degradation']} vs {coefficients['c_rescue']}); "
                "do-no-harm has hard priority over rescue."
            )
        modes[mode] = coefficients

    # Design section 11.6: initialization has no valid 2nd/3rd-difference history at a true
    # trial start, so those coefficients must be zero rather than merely unused.
    init = modes[MODE_INITIALIZATION]
    if init["c_smooth_delta2"] != 0.0 or init["c_smooth_delta3"] != 0.0:
        raise SRPDIKConfigError(
            f"{source}: initialization mode must set c_smooth_delta2 and c_smooth_delta3 to 0 "
            "(no valid acceleration/jerk history exists at a true trial start)."
        )

    return RewardConfig(
        success_tier=success_tier,
        error_scales=error_scales,
        iteration_normalizer=_positive(
            _require(raw, "iteration_normalizer", source), "iteration_normalizer", source
        ),
        smoothness_scales=smoothness_scales,
        margin_penalty=margin_penalty,
        modes=modes,
        config_hash=sha256_payload({"tier": success_tier, "modes": modes, "scales": error_scales}),
    )


# ---------------------------------------------------------------------------------------
# Composed environment config
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class EnvConfig:
    """Fully validated configuration for one environment instance."""

    observation: ObservationConfig
    action: ActionConfig
    safety: SafetyConfig
    reward: RewardConfig
    dls: dict
    success_tiers: dict
    environment: dict
    source_name: str
    component_hashes: dict = field(default_factory=dict)

    @property
    def horizon(self) -> int:
        return int(self.environment["horizon"])

    @property
    def split(self) -> str:
        return str(self.environment["split"])

    @property
    def training_mode(self) -> bool:
        return bool(self.environment["training_mode"])


_VALID_EPISODE_KINDS = {"initialization", "tracking", "mixed"}
_VALID_RESET_STRATEGIES = {"locked_dls_prefix_burn_in", "trial_start_only"}


def load_env_config(name_or_path: Union[str, Path] = "base.json") -> EnvConfig:
    """Load and validate a composed environment config (``base.json``/``smoke_env.json``).

    Every referenced component config is loaded and validated too, so an EnvConfig can never
    hold a partially-checked component.
    """
    path = Path(name_or_path)
    if not path.is_absolute() and path.parent == Path("."):
        path = config_path(str(name_or_path))
    source = str(path)
    raw = load_json(path)
    _check_status(raw, source)

    components = _require(raw, "components", source)
    base_dir = path.parent

    observation = load_observation_config(base_dir / components["observation"])
    action = load_action_config(base_dir / components["action"])
    safety = load_safety_config(base_dir / components["safety"])
    reward = load_reward_config(base_dir / components["reward"])

    from srpdik.dls.locked_config import (
        load_locked_dls_config,
        load_success_tiers,
        locked_config_hash,
    )

    dls_path = base_dir / components["dls_locked"]
    dls = load_locked_dls_config(dls_path)
    tiers = load_success_tiers(dls_path)

    environment = dict(_require(raw, "environment", source))
    horizon = int(_require(environment, "horizon", source))
    if horizon < 1:
        raise SRPDIKConfigError(f"{source}: environment.horizon must be >= 1, got {horizon}")
    episode_kind = str(_require(environment, "episode_kind", source))
    if episode_kind not in _VALID_EPISODE_KINDS:
        raise SRPDIKConfigError(
            f"{source}: environment.episode_kind must be one of {sorted(_VALID_EPISODE_KINDS)}"
        )
    strategy = str(_require(environment, "tracking_window_reset_strategy", source))
    if strategy not in _VALID_RESET_STRATEGIES:
        raise SRPDIKConfigError(
            f"{source}: tracking_window_reset_strategy must be one of "
            f"{sorted(_VALID_RESET_STRATEGIES)}"
        )
    ratio = float(_require(environment, "initialization_episode_ratio", source))
    if not 0.0 <= ratio <= 1.0:
        raise SRPDIKConfigError(
            f"{source}: initialization_episode_ratio must be in [0, 1], got {ratio}"
        )
    burn_in = int(_require(environment, "max_burn_in_waypoints", source))
    if burn_in < 0:
        raise SRPDIKConfigError(f"{source}: max_burn_in_waypoints must be >= 0")

    return EnvConfig(
        observation=observation,
        action=action,
        safety=safety,
        reward=reward,
        dls=dls,
        success_tiers=tiers,
        environment=environment,
        source_name=path.name,
        component_hashes={
            "observation": observation.config_hash,
            "action": action.config_hash,
            "safety": safety.config_hash,
            "reward": reward.config_hash,
            "dls": locked_config_hash(dls_path),
        },
    )
