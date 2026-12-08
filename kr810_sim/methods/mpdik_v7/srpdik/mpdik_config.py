"""Config loading and validation for KR810-MPDIK-V7-REWARD-ONLY-DLS-FIRST-PPO-RESCUE-20D
(kr810_mpdik_v7).

V7 is a **reward-only** revision of V6 (``kr810_mpdik_v6``): the observation schema (20-D
target-aware observation, ``configs/mpdik_training_v7.json``), the action schema, the
environment/sampling contract, and the PPO hyperparameters are all byte/semantic-equivalent to
V6's. Only the reward schema (``configs/mpdik_reward_v7.json``, ``load_mpdik_reward_config``
below) and the config filenames/method identity changed:

1. Config filenames. V7 reads ``mpdik_training_v7.json`` (observation + action +
   environment/sampling), ``mpdik_reward_v7.json`` and ``mpdik_ppo_v7.json``.

2. Sampling. ``sampling.trial_order`` is still locked to ``deterministic_fixed_partition_by_env``
   (unchanged from V1-V6): the 630 trials are dealt to the environments by a fixed rule, never
   permuted and never randomly sampled.

3. Seed. ``ppo.seed`` is locked to the internal reproducibility seed 11
   (``REPRODUCIBILITY_SEED``), unchanged from V1-V6. It initializes the actor/critic and PPO's
   action sampling and nothing else -- it does not select the dataset, the trials or the output
   directory.

4. ``ppo.max_ppo_attempts_per_failed_waypoint`` is unchanged from V6: a failed waypoint's PPO
   rescue never runs more than 1000 attempts (V6/V7 spec section 6.1).

Success thresholds are unchanged from V1-V6: ``load_mpdik_reward_config`` cross-checks the reward
thresholds against ``configs/standard.json``, and ``assert_standard_consistency`` additionally
cross-checks the reward config's ``dls_max_iterations`` against the locked DLS solver's own
``max_iterations``, so a V7 run can never silently score against a different iteration budget than
the one DLS actually used.

Fail-closed, exactly like V1-V6: a missing key or an out-of-range value raises
``SRPDIKConfigError`` rather than being silently defaulted. Every MPDIK config file must declare
``"method": "KR810-MPDIK-V7-REWARD-ONLY-DLS-FIRST-PPO-RESCUE-20D"``; a file missing that marker is
rejected before any value is read -- this also means a V6 (or older) config, or a V7 reward config
that still declares V6's ``success_scale``/``orientation_weight``/``initial_mde``/``initial_moe``
keys under their old meaning, is refused outright, not silently reinterpreted under V7 rules.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Union

import numpy as np

from srpdik.dls.locked_config import verify_standard_config
from srpdik.exceptions import SRPDIKConfigError
from srpdik.mpdik_constants import (
    ACTION_DIM,
    ACTION_HIGH,
    ACTION_LOW,
    ACTION_SCHEMA_VERSION,
    CONTINUITY_CLIP,
    CONTINUITY_WEIGHT,
    DISTANCE_ERROR_THRESHOLD_M,
    INCOMPLETE_ATTEMPT_PENALTY,
    KNOWN_RECOVERY_POLICIES,
    MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT,
    METHOD_NAME,
    NUM_TRIALS,
    OBSERVATION_DIM,
    OBSERVATION_SCHEMA_VERSION,
    ORIENTATION_ERROR_THRESHOLD_DEG,
    ORIENTATION_PROGRESS_WEIGHT,
    POSITION_PROGRESS_WEIGHT,
    PROGRESS_CLIP,
    QUATERNION_CONVENTION,
    RECOVERY_POLICY_BEST_FINITE_RESCUE_PROPAGATION,
    REGRESSION_DAMPING,
    SUCCESS_BASE,
    SUCCESS_PRECISION_BONUS,
    TIMEOUT_REWARD,
    TOTAL_TIMESTEPS_REQUESTED,
    WAYPOINTS_PER_TRIAL,
)
from srpdik.paths import config_path
from srpdik.utils.checksum import sha256_payload
from srpdik.utils.json_io import load_json

_ALLOWED_STATUS = "engineering_default"
_TUNED_STATUSES = {"tuned", "optimal", "validated", "locked"}
_ALLOWED_ACTIVATIONS = {"tanh", "relu", "elu", "gelu"}
_ALLOWED_POLICY_CLASSES = {"MlpPolicy"}
_ALLOWED_DEVICES = {"cpu", "cuda", "auto"}

TRAINING_CONFIG_FILENAME = "mpdik_training_v7.json"
REWARD_CONFIG_FILENAME = "mpdik_reward_v7.json"
PPO_CONFIG_FILENAME = "mpdik_ppo_v7.json"

#: The locked internal reproducibility seed. Not a CLI parameter, not a dataset selector, not a
#: run identifier: it seeds the actor/critic initialization, torch/numpy/gymnasium and PPO's
#: action sampling so that the same training run reproduces. V7 ships no multi-seed runner.
REPRODUCIBILITY_SEED = 11

#: The locked trial-scheduling rule (see kr810_mpdik.deterministic_trial_scheduler). Unchanged
#: from V1-V6.
TRIAL_ORDER = "deterministic_fixed_partition_by_env"
WAYPOINT_ORDER = "sequential_0_to_199"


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


def _finite_number(value, name: str, source: str) -> float:
    number = float(value)
    if not np.isfinite(number):
        raise SRPDIKConfigError(f"{source}: {name} must be finite, got {value!r}")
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
            f"that is not explicitly marked as MPDIK-V7, including a V1-V6 config); got {declared!r}"
        )


def _resolve(path_or_name: Union[str, Path]) -> Path:
    path = Path(path_or_name)
    if path.is_absolute() or path.parent != Path("."):
        return path
    return config_path(str(path))


def _load_training_document(path: Optional[Union[str, Path]] = None):
    source_path = _resolve(path or TRAINING_CONFIG_FILENAME)
    source = str(source_path)
    raw = load_json(source_path)
    _check_status(raw, source)
    _check_method(raw, source)
    return raw, source


# ---------------------------------------------------------------------------------------
# Observation
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MPDIKObservationConfig:
    schema_version: str
    observation_dim: int
    position_error_scale_m: float
    target_position_scale_m: float
    orientation_error_scale_rad: float
    config_hash: str


def load_mpdik_observation_config(
    path: Optional[Union[str, Path]] = None,
) -> MPDIKObservationConfig:
    raw_doc, source = _load_training_document(path)
    raw = dict(_require(raw_doc, "observation", source))

    dim = int(_require(raw, "observation_dim", source))
    if dim != OBSERVATION_DIM:
        raise SRPDIKConfigError(f"{source}: observation_dim must be {OBSERVATION_DIM}, got {dim}")
    schema_version = str(_require(raw, "schema_version", source))
    if schema_version != OBSERVATION_SCHEMA_VERSION:
        raise SRPDIKConfigError(
            f"{source}: schema_version {schema_version!r} != {OBSERVATION_SCHEMA_VERSION!r}"
        )
    dtype = str(raw.get("dtype", "float32"))
    if dtype != "float32":
        raise SRPDIKConfigError(f"{source}: observation dtype is locked to float32, got {dtype!r}")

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
    position_error_scale_m = _positive(
        _require(normalization, "position_error_scale_m", source), "position_error_scale_m", source
    )
    target_position_scale_m = _positive(
        _require(normalization, "target_position_scale_m", source),
        "target_position_scale_m",
        source,
    )
    orientation_error_scale_rad = _positive(
        _require(normalization, "orientation_error_scale_rad", source),
        "orientation_error_scale_rad",
        source,
    )

    return MPDIKObservationConfig(
        schema_version=schema_version,
        observation_dim=dim,
        position_error_scale_m=position_error_scale_m,
        target_position_scale_m=target_position_scale_m,
        orientation_error_scale_rad=orientation_error_scale_rad,
        config_hash=sha256_payload(
            {
                "schema": schema_version,
                "position_error_scale_m": position_error_scale_m,
                "target_position_scale_m": target_position_scale_m,
                "orientation_error_scale_rad": orientation_error_scale_rad,
            }
        ),
    )


# ---------------------------------------------------------------------------------------
# Action
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MPDIKActionConfig:
    schema_version: str
    action_dim: int
    action_low: float
    action_high: float
    mapping: str
    config_hash: str


def load_mpdik_action_config(path: Optional[Union[str, Path]] = None) -> MPDIKActionConfig:
    raw_doc, source = _load_training_document(path)
    raw = dict(_require(raw_doc, "action", source))

    action_dim = int(_require(raw, "action_dim", source))
    if action_dim != ACTION_DIM:
        raise SRPDIKConfigError(f"{source}: action_dim must be {ACTION_DIM}, got {action_dim}")
    schema_version = str(raw.get("schema_version", ACTION_SCHEMA_VERSION))
    if schema_version != ACTION_SCHEMA_VERSION:
        raise SRPDIKConfigError(
            f"{source}: action schema_version {schema_version!r} != {ACTION_SCHEMA_VERSION!r}"
        )
    action_low = float(_require(raw, "action_low", source))
    action_high = float(_require(raw, "action_high", source))
    if not (action_low == ACTION_LOW and action_high == ACTION_HIGH):
        raise SRPDIKConfigError(f"{source}: action range is locked to [{ACTION_LOW}, {ACTION_HIGH}]")
    mapping = str(_require(raw, "mapping", source))
    if mapping != "absolute_dls_seed":
        raise SRPDIKConfigError(
            f"{source}: mapping must be 'absolute_dls_seed' (V6's action is a DLS initial seed for "
            f"one PPO rescue attempt, never a residual/delta and never a final joint target scored "
            f"on its own); got {mapping!r}"
        )

    return MPDIKActionConfig(
        schema_version=schema_version,
        action_dim=action_dim,
        action_low=action_low,
        action_high=action_high,
        mapping=mapping,
        config_hash=sha256_payload(
            {"schema": schema_version, "dim": action_dim, "low": action_low, "high": action_high,
             "mapping": mapping}
        ),
    )


# ---------------------------------------------------------------------------------------
# Reward (V7 spec section 4/5: the bounded, normalized TCR_bounded+TPR_normalized+r_attempt+
# r_continuity formula -- a reward-only revision of V6's unbounded paper TCR+TPR formula)
# ---------------------------------------------------------------------------------------

#: V6 key names this V7 loader refuses under their old meaning (V7 spec section 5): a reward
#: config that still declares any of these is almost certainly an un-migrated V6 file, not a V7
#: one, so it is rejected before any value is read rather than silently misinterpreted.
_V6_ONLY_REWARD_KEYS = (
    "incomplete_tcr",
    "success_scale",
    "orientation_weight",
    "proximity_divisor",
    "initial_mde",
    "initial_moe",
)


@dataclass(frozen=True)
class MPDIKRewardConfig:
    distance_error_threshold_m: float
    orientation_error_threshold_deg: float
    success_base: float
    success_precision_bonus: float
    position_progress_weight: float
    orientation_progress_weight: float
    regression_damping: float
    progress_clip: float
    incomplete_attempt_penalty: float
    continuity_weight: float
    continuity_clip: float
    max_attempts: int
    timeout_reward: float
    dls_max_iterations: int
    use_rmse_in_reward: bool
    use_late_penalty: bool
    use_fixed_initial_mde_moe: bool
    config_hash: str

    @property
    def position_threshold_m(self) -> float:
        """Alias used by the standard-consistency assertions."""
        return self.distance_error_threshold_m

    @property
    def orientation_threshold_deg(self) -> float:
        """Alias used by the standard-consistency assertions."""
        return self.orientation_error_threshold_deg


def load_mpdik_reward_config(path: Optional[Union[str, Path]] = None) -> MPDIKRewardConfig:
    source_path = _resolve(path or REWARD_CONFIG_FILENAME)
    source = str(source_path)
    raw = load_json(source_path)
    _check_status(raw, source)
    _check_method(raw, source)

    top_level_v6_keys = [key for key in _V6_ONLY_REWARD_KEYS if key in raw]
    if top_level_v6_keys:
        raise SRPDIKConfigError(
            f"{source}: declares V6-only reward key(s) {top_level_v6_keys} at the top level; "
            "V7's reward schema does not use success_scale, orientation_weight, "
            "proximity_divisor, initial_mde or initial_moe at runtime (see REWARD_V7.md). Put "
            "them under '_deprecated_v6_keys_not_used_at_runtime' for backward audit instead."
        )

    det = _positive(
        _require(raw, "position_threshold_m", source), "position_threshold_m", source
    )
    oet_deg = _positive(
        _require(raw, "orientation_threshold_deg", source),
        "orientation_threshold_deg",
        source,
    )

    # The single source of truth: configs/standard.json. Both thresholds must equal it exactly.
    standard = verify_standard_config()
    problems = []
    if det != float(standard["position_threshold_m"]):
        problems.append(
            f"position_threshold_m {det} != configs/standard.json position_threshold_m "
            f"{standard['position_threshold_m']}"
        )
    if oet_deg != float(standard["orientation_threshold_deg"]):
        problems.append(
            f"orientation_threshold_deg {oet_deg} != configs/standard.json "
            f"orientation_threshold_deg {standard['orientation_threshold_deg']}"
        )
    # Redundant belt-and-braces: the module constants are themselves read from standard.json.
    if det != DISTANCE_ERROR_THRESHOLD_M:
        problems.append(f"position_threshold_m {det} != {DISTANCE_ERROR_THRESHOLD_M}")
    if oet_deg != ORIENTATION_ERROR_THRESHOLD_DEG:
        problems.append(
            f"orientation_threshold_deg {oet_deg} != {ORIENTATION_ERROR_THRESHOLD_DEG}"
        )
    if problems:
        raise SRPDIKConfigError(
            f"{source}: reward thresholds must equal the single standard success definition:\n- "
            + "\n- ".join(problems)
        )

    success_base = float(_require(raw, "success_base", source))
    if success_base != SUCCESS_BASE:
        raise SRPDIKConfigError(f"{source}: success_base is locked to {SUCCESS_BASE}, got {success_base}")
    success_precision_bonus = float(_require(raw, "success_precision_bonus", source))
    if success_precision_bonus != SUCCESS_PRECISION_BONUS:
        raise SRPDIKConfigError(
            f"{source}: success_precision_bonus is locked to {SUCCESS_PRECISION_BONUS}, "
            f"got {success_precision_bonus}"
        )
    position_progress_weight = float(_require(raw, "position_progress_weight", source))
    if position_progress_weight != POSITION_PROGRESS_WEIGHT:
        raise SRPDIKConfigError(
            f"{source}: position_progress_weight is locked to {POSITION_PROGRESS_WEIGHT}, "
            f"got {position_progress_weight}"
        )
    orientation_progress_weight = float(_require(raw, "orientation_progress_weight", source))
    if orientation_progress_weight != ORIENTATION_PROGRESS_WEIGHT:
        raise SRPDIKConfigError(
            f"{source}: orientation_progress_weight is locked to {ORIENTATION_PROGRESS_WEIGHT}, "
            f"got {orientation_progress_weight}"
        )
    if position_progress_weight != orientation_progress_weight:
        raise SRPDIKConfigError(
            f"{source}: position_progress_weight ({position_progress_weight}) must equal "
            f"orientation_progress_weight ({orientation_progress_weight}) -- V7 spec section 4.3 "
            "requires equal weighting"
        )
    regression_damping = float(_require(raw, "regression_damping", source))
    if regression_damping != REGRESSION_DAMPING:
        raise SRPDIKConfigError(
            f"{source}: regression_damping is locked to {REGRESSION_DAMPING}, got {regression_damping}"
        )
    progress_clip = float(_require(raw, "progress_clip", source))
    if progress_clip != PROGRESS_CLIP:
        raise SRPDIKConfigError(
            f"{source}: progress_clip is locked to {PROGRESS_CLIP}, got {progress_clip}"
        )
    incomplete_attempt_penalty = float(_require(raw, "incomplete_attempt_penalty", source))
    if incomplete_attempt_penalty != INCOMPLETE_ATTEMPT_PENALTY:
        raise SRPDIKConfigError(
            f"{source}: incomplete_attempt_penalty is locked to {INCOMPLETE_ATTEMPT_PENALTY}, "
            f"got {incomplete_attempt_penalty}"
        )
    continuity_weight = float(_require(raw, "continuity_weight", source))
    if continuity_weight != CONTINUITY_WEIGHT:
        raise SRPDIKConfigError(
            f"{source}: continuity_weight is locked to {CONTINUITY_WEIGHT}, got {continuity_weight}"
        )
    continuity_clip = float(_require(raw, "continuity_clip", source))
    if continuity_clip != CONTINUITY_CLIP:
        raise SRPDIKConfigError(
            f"{source}: continuity_clip is locked to {CONTINUITY_CLIP}, got {continuity_clip}"
        )
    max_attempts = _positive_int(_require(raw, "max_attempts", source), "max_attempts", source)
    if max_attempts != MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT:
        raise SRPDIKConfigError(
            f"{source}: max_attempts is locked to {MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT}, "
            f"got {max_attempts}"
        )
    timeout_reward = float(_require(raw, "timeout_reward", source))
    if timeout_reward != TIMEOUT_REWARD:
        raise SRPDIKConfigError(
            f"{source}: timeout_reward is locked to {TIMEOUT_REWARD}, got {timeout_reward}"
        )
    dls_max_iterations = _positive_int(
        _require(raw, "dls_max_iterations", source), "dls_max_iterations", source
    )
    if dls_max_iterations != 300:
        raise SRPDIKConfigError(
            f"{source}: dls_max_iterations is locked to 300 (the DLS solver's own "
            f"max_iterations), got {dls_max_iterations}"
        )

    use_rmse_in_reward = bool(_require(raw, "use_rmse_in_reward", source))
    if use_rmse_in_reward is not False:
        raise SRPDIKConfigError(f"{source}: use_rmse_in_reward must be false (V7 spec section 4.8)")
    use_late_penalty = bool(_require(raw, "use_late_penalty", source))
    if use_late_penalty is not False:
        raise SRPDIKConfigError(f"{source}: use_late_penalty must be false (V7 spec section 4.5)")
    use_fixed_initial_mde_moe = bool(_require(raw, "use_fixed_initial_mde_moe", source))
    if use_fixed_initial_mde_moe is not False:
        raise SRPDIKConfigError(
            f"{source}: use_fixed_initial_mde_moe must be false (V7 spec section 4.2)"
        )

    return MPDIKRewardConfig(
        distance_error_threshold_m=det,
        orientation_error_threshold_deg=oet_deg,
        success_base=success_base,
        success_precision_bonus=success_precision_bonus,
        position_progress_weight=position_progress_weight,
        orientation_progress_weight=orientation_progress_weight,
        regression_damping=regression_damping,
        progress_clip=progress_clip,
        incomplete_attempt_penalty=incomplete_attempt_penalty,
        continuity_weight=continuity_weight,
        continuity_clip=continuity_clip,
        max_attempts=max_attempts,
        timeout_reward=timeout_reward,
        dls_max_iterations=dls_max_iterations,
        use_rmse_in_reward=use_rmse_in_reward,
        use_late_penalty=use_late_penalty,
        use_fixed_initial_mde_moe=use_fixed_initial_mde_moe,
        config_hash=sha256_payload(
            {
                "det": det,
                "oet_deg": oet_deg,
                "success_base": success_base,
                "success_precision_bonus": success_precision_bonus,
                "position_progress_weight": position_progress_weight,
                "orientation_progress_weight": orientation_progress_weight,
                "regression_damping": regression_damping,
                "progress_clip": progress_clip,
                "incomplete_attempt_penalty": incomplete_attempt_penalty,
                "continuity_weight": continuity_weight,
                "continuity_clip": continuity_clip,
                "max_attempts": max_attempts,
                "timeout_reward": timeout_reward,
                "dls_max_iterations": dls_max_iterations,
                "use_rmse_in_reward": use_rmse_in_reward,
                "use_late_penalty": use_late_penalty,
                "use_fixed_initial_mde_moe": use_fixed_initial_mde_moe,
            }
        ),
    )


# ---------------------------------------------------------------------------------------
# Environment / sampling
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MPDIKEnvConfig:
    task_mode: str
    num_trials: int
    waypoints_per_trial: int
    trajectory_horizon: int
    quaternion_convention: str
    recovery_policy: str
    max_ppo_attempts_per_failed_waypoint: int
    trial_order: str
    waypoint_order: str
    config_hash: str


def load_mpdik_env_config(path: Optional[Union[str, Path]] = None) -> MPDIKEnvConfig:
    raw_doc, source = _load_training_document(path)
    raw = dict(_require(raw_doc, "environment", source))
    sampling = dict(_require(raw_doc, "sampling", source))

    task_mode = str(_require(raw, "task_mode", source))
    if task_mode != "trajectory":
        raise SRPDIKConfigError(
            f"{source}: task_mode is locked to 'trajectory' (Dataset V5 is a 630 x 200 waypoint "
            f"trajectory dataset); got {task_mode!r}"
        )

    num_trials = _positive_int(_require(raw, "num_trials", source), "num_trials", source)
    if num_trials != NUM_TRIALS:
        raise SRPDIKConfigError(f"{source}: num_trials must be {NUM_TRIALS}, got {num_trials}")
    waypoints = _positive_int(
        _require(raw, "waypoints_per_trial", source), "waypoints_per_trial", source
    )
    if waypoints != WAYPOINTS_PER_TRIAL:
        raise SRPDIKConfigError(
            f"{source}: waypoints_per_trial must be {WAYPOINTS_PER_TRIAL}, got {waypoints}"
        )
    horizon = _positive_int(
        raw.get("trajectory_horizon", WAYPOINTS_PER_TRIAL), "trajectory_horizon", source
    )
    if horizon > waypoints:
        raise SRPDIKConfigError(
            f"{source}: trajectory_horizon {horizon} exceeds waypoints_per_trial {waypoints}"
        )

    quaternion_convention = str(raw.get("quaternion_convention", QUATERNION_CONVENTION))
    if quaternion_convention != QUATERNION_CONVENTION:
        raise SRPDIKConfigError(
            f"{source}: quaternion_convention is locked to {QUATERNION_CONVENTION!r}, got "
            f"{quaternion_convention!r}"
        )

    recovery_policy = str(
        raw.get("recovery_policy", RECOVERY_POLICY_BEST_FINITE_RESCUE_PROPAGATION)
    )
    if recovery_policy not in KNOWN_RECOVERY_POLICIES:
        raise SRPDIKConfigError(
            f"{source}: recovery_policy must be one of {sorted(KNOWN_RECOVERY_POLICIES)}"
        )

    max_ppo_attempts = _positive_int(
        raw.get("max_ppo_attempts_per_failed_waypoint", MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT),
        "max_ppo_attempts_per_failed_waypoint",
        source,
    )
    if max_ppo_attempts != MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT:
        raise SRPDIKConfigError(
            f"{source}: max_ppo_attempts_per_failed_waypoint is locked to "
            f"{MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT}, got {max_ppo_attempts}"
        )

    trial_order = str(_require(sampling, "trial_order", source))
    if trial_order != TRIAL_ORDER:
        raise SRPDIKConfigError(
            f"{source}: sampling.trial_order is locked to {TRIAL_ORDER!r} (the 630 trials are "
            f"dealt to the environments by a fixed rule, never permuted and never randomly "
            f"sampled); got {trial_order!r}"
        )
    waypoint_order = str(_require(sampling, "waypoint_order", source))
    if waypoint_order != WAYPOINT_ORDER:
        raise SRPDIKConfigError(
            f"{source}: sampling.waypoint_order is locked to {WAYPOINT_ORDER!r} (waypoints "
            f"inside a trial are never shuffled)"
        )
    if sampling.get("shuffle_waypoints") is not False:
        raise SRPDIKConfigError(f"{source}: sampling.shuffle_waypoints must be false")
    if sampling.get("shuffle_trials") is not False:
        raise SRPDIKConfigError(f"{source}: sampling.shuffle_trials must be false")
    if sampling.get("random_trial_sampling") is not False:
        raise SRPDIKConfigError(f"{source}: sampling.random_trial_sampling must be false")
    if sampling.get("reset_q_seed_per_waypoint") is not False:
        raise SRPDIKConfigError(f"{source}: sampling.reset_q_seed_per_waypoint must be false")

    return MPDIKEnvConfig(
        task_mode=task_mode,
        num_trials=num_trials,
        waypoints_per_trial=waypoints,
        trajectory_horizon=horizon,
        quaternion_convention=quaternion_convention,
        recovery_policy=recovery_policy,
        max_ppo_attempts_per_failed_waypoint=max_ppo_attempts,
        trial_order=trial_order,
        waypoint_order=waypoint_order,
        config_hash=sha256_payload(
            {
                "task_mode": task_mode,
                "num_trials": num_trials,
                "waypoints": waypoints,
                "horizon": horizon,
                "quaternion": quaternion_convention,
                "recovery_policy": recovery_policy,
                "max_ppo_attempts_per_failed_waypoint": max_ppo_attempts,
                "trial_order": trial_order,
                "waypoint_order": waypoint_order,
            }
        ),
    )


# ---------------------------------------------------------------------------------------
# PPO
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MPDIKPPOConfig:
    """Validated PPO hyperparameters, pinned to the 20-D/7-D MPDIK-V6 spaces.

    Not retuned from V5: every numeric value here is identical to
    ``kr810_mpdik_v6/configs/mpdik_ppo_v6.json``. Only ``dimensions.observation_dim`` changed
    (28 -> 20), because the environment's observation space changed.
    """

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
    max_ppo_attempts_per_failed_waypoint: int
    observation_dim: int
    action_dim: int
    source_name: str
    config_hash: str
    #: Default periodic-checkpoint interval in timesteps. Orchestration only: it is deliberately
    #: NOT part of ``as_dict()``/``config_hash``, so changing how often checkpoints are written
    #: never changes the PPO config identity of the run.
    checkpoint_interval_timesteps: int = 51200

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
            "max_ppo_attempts_per_failed_waypoint": self.max_ppo_attempts_per_failed_waypoint,
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
        }

    @property
    def rollout_buffer_size(self) -> int:
        return int(self.n_steps) * int(self.n_envs)

    @property
    def minimum_smoke_timesteps(self) -> int:
        """2 * n_steps * n_envs -- two rollouts, so at least one PPO update is guaranteed."""
        return 2 * self.rollout_buffer_size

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
    source_path = _resolve(path or PPO_CONFIG_FILENAME)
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
        raise SRPDIKConfigError(
            f"{source}: policy_class must be one of {sorted(_ALLOWED_POLICY_CLASSES)}"
        )
    activation = str(policy.get("activation", "tanh")).lower()
    if activation not in _ALLOWED_ACTIVATIONS:
        raise SRPDIKConfigError(
            f"{source}: activation {activation!r} not in {sorted(_ALLOWED_ACTIVATIONS)}"
        )
    device = str(ppo.get("device", "cpu")).lower()
    if device not in _ALLOWED_DEVICES:
        raise SRPDIKConfigError(f"{source}: device must be one of {sorted(_ALLOWED_DEVICES)}")

    n_envs = _positive_int(ppo.get("n_envs", 4), "n_envs", source)
    seed = int(_require(ppo, "seed", source))
    if seed != REPRODUCIBILITY_SEED:
        raise SRPDIKConfigError(
            f"{source}: ppo.seed is locked to the internal reproducibility seed "
            f"{REPRODUCIBILITY_SEED} and is not a tunable parameter (it initializes the "
            f"actor/critic and PPO action sampling; it never selects the dataset, the trials or "
            f"the output directory); got {seed}"
        )
    total_timesteps_requested = _positive_int(
        _require(raw, "total_timesteps_requested", source), "total_timesteps_requested", source
    )
    if total_timesteps_requested != TOTAL_TIMESTEPS_REQUESTED:
        raise SRPDIKConfigError(
            f"{source}: total_timesteps_requested is locked to {TOTAL_TIMESTEPS_REQUESTED}, "
            f"got {total_timesteps_requested}"
        )
    max_ppo_attempts = _positive_int(
        raw.get("max_ppo_attempts_per_failed_waypoint", MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT),
        "max_ppo_attempts_per_failed_waypoint",
        source,
    )
    if max_ppo_attempts != MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT:
        raise SRPDIKConfigError(
            f"{source}: max_ppo_attempts_per_failed_waypoint is locked to "
            f"{MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT}, got {max_ppo_attempts}"
        )
    checkpoint_interval = _positive_int(
        raw.get("checkpoint_interval_timesteps", 51200),
        "checkpoint_interval_timesteps",
        source,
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
        max_ppo_attempts_per_failed_waypoint=max_ppo_attempts,
        observation_dim=observation_dim,
        action_dim=action_dim,
        source_name=Path(source).name,
        config_hash="",
        checkpoint_interval_timesteps=checkpoint_interval,
    )
    config.validate_against_rollout(n_envs)
    payload = config.as_dict()
    return MPDIKPPOConfig(**{**config.__dict__, "config_hash": sha256_payload(payload)})


@dataclass(frozen=True)
class MPDIKFullConfig:
    """Everything one MPDIK V7 training/evaluation run needs, hashed as one unit."""

    observation: MPDIKObservationConfig
    action: MPDIKActionConfig
    reward: MPDIKRewardConfig
    environment: MPDIKEnvConfig
    ppo: MPDIKPPOConfig
    standard: dict = field(default_factory=dict)
    component_hashes: dict = field(default_factory=dict)

    def assert_standard_consistency(self) -> None:
        """Hard-fail unless the reward thresholds and DLS iteration budget are exactly what
        ``configs/standard.json`` and ``configs/dls_locked.json`` declare::

            reward.position_threshold_m     == standard.position_threshold_m
            reward.orientation_threshold_deg == standard.orientation_threshold_deg
            reward.dls_max_iterations       == dls_locked.max_iterations
        """
        problems = []
        if self.reward.position_threshold_m != float(self.standard["position_threshold_m"]):
            problems.append(
                f"reward.position_threshold_m {self.reward.position_threshold_m} != "
                f"standard.position_threshold_m {self.standard['position_threshold_m']}"
            )
        if self.reward.orientation_threshold_deg != float(
            self.standard["orientation_threshold_deg"]
        ):
            problems.append(
                f"reward.orientation_threshold_deg {self.reward.orientation_threshold_deg} != "
                f"standard.orientation_threshold_deg {self.standard['orientation_threshold_deg']}"
            )
        from srpdik.dls.locked_config import load_locked_dls_config

        dls = load_locked_dls_config()
        if float(dls["position_success_threshold_m"]) != float(
            self.standard["position_threshold_m"]
        ):
            problems.append("dls position_success_threshold_m != standard.position_threshold_m")
        if float(dls["orientation_success_threshold_deg"]) != float(
            self.standard["orientation_threshold_deg"]
        ):
            problems.append(
                "dls orientation_success_threshold_deg != standard.orientation_threshold_deg"
            )
        if int(dls["max_iterations"]) != int(self.reward.dls_max_iterations):
            problems.append(
                f"reward.dls_max_iterations {self.reward.dls_max_iterations} != "
                f"dls_locked.max_iterations {dls['max_iterations']}"
            )
        if int(self.ppo.max_ppo_attempts_per_failed_waypoint) != int(
            self.environment.max_ppo_attempts_per_failed_waypoint
        ):
            problems.append(
                "ppo.max_ppo_attempts_per_failed_waypoint != "
                "environment.max_ppo_attempts_per_failed_waypoint"
            )
        if problems:
            raise SRPDIKConfigError(
                "MPDIK V7 standard-consistency check failed:\n- " + "\n- ".join(problems)
            )


def load_mpdik_full_config(
    *,
    training_path: Union[str, Path] = TRAINING_CONFIG_FILENAME,
    reward_path: Union[str, Path] = REWARD_CONFIG_FILENAME,
    ppo_path: Union[str, Path] = PPO_CONFIG_FILENAME,
) -> MPDIKFullConfig:
    observation = load_mpdik_observation_config(training_path)
    action = load_mpdik_action_config(training_path)
    reward = load_mpdik_reward_config(reward_path)
    environment = load_mpdik_env_config(training_path)
    ppo = load_mpdik_ppo_config(ppo_path)
    standard = verify_standard_config()

    config = MPDIKFullConfig(
        observation=observation,
        action=action,
        reward=reward,
        environment=environment,
        ppo=ppo,
        standard=standard,
        component_hashes={
            "observation": observation.config_hash,
            "action": action.config_hash,
            "reward": reward.config_hash,
            "environment": environment.config_hash,
            "ppo": ppo.config_hash,
            "standard": sha256_payload(standard),
        },
    )
    config.assert_standard_consistency()
    return config
