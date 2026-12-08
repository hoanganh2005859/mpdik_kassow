"""MPDIK V6 checkpoints: an SB3 model plus a manifest that carries its own preconditions.

Carried over from ``kr810_mpdik_v5/kr810_mpdik/checkpoint.py``. Every V5 guard is kept (method,
observation schema/dim, action semantics, reward schema, the two standard thresholds, the DLS
locked-config hash, the reward/env config hashes, the model checksum, the dataset hash, the
rollout geometry, the seed policy, the fixed-partition scheduler state) and V6 changes only what
the observation schema, the reward schema and the step semantics actually became:

    - observation_dim 28 -> 20 (V5's 28-D target-aware rescue observation minus
      previous_ppo_action(7) and attempt_progress(1); nothing added)
    - reward_schema_version: the V3/paper TCR+TPR formula, replacing V5's rescue-only
      progress/precision/continuity/duplicate-action reward
    - mpdik_step_semantics: "DLS-first baseline (discarded on failure); on failure, up to 1000 PPO
      rescue attempts, each an absolute-seed PPO action plus one full DLS solve. The first
      attempt's observation is built from q_waypoint_start; after each finite rescue failure,
      q_current is updated to that attempt's own q_solution to build the next observation. Each
      individual DLS solve starts from the absolute seed PPO just produced, never from
      q_waypoint_start itself and never from the discarded baseline." (V5's baseline failure was
      likewise discarded; V6 states this rescue-state transition explicitly, replacing an early
      V6 draft's ambiguous one-line summary of the same rescue loop)
    - unchanged locked fields: ``max_ppo_attempts_per_failed_waypoint`` (1000),
      ``dls_full_solve_per_ppo_attempt`` (true), ``expected_actual_total_timesteps`` (401408)

A V5 checkpoint is never silently accepted: V5 manifests declare
``manifest_version = "mpdik-checkpoint-v5.0.0"``, ``package_name = "kr810_mpdik_v6"`` and
``observation_dim = 28``. ``assert_mpdik_v6_compatible`` rejects all three explicitly, with a
message that names the observation-schema mismatch by number (28 vs 20) rather than a generic
"incompatible checkpoint" error, so a V5 (or V3/V4) checkpoint can never be loaded as if it were V6.
"""

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from srpdik.exceptions import CheckpointError
from srpdik.mpdik_config import REPRODUCIBILITY_SEED
from srpdik.mpdik_constants import (
    ACTION_DIM,
    ACTION_SCHEMA_VERSION,
    DISTANCE_ERROR_THRESHOLD_M,
    DLS_MAX_ITERATIONS,
    EXPECTED_ACTUAL_TOTAL_TIMESTEPS,
    MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT,
    METHOD_NAME,
    METHOD_VERSION,
    OBSERVATION_DIM,
    OBSERVATION_SCHEMA_VERSION,
    ORIENTATION_ERROR_THRESHOLD_DEG,
    QUATERNION_CONVENTION,
    REWARD_SCHEMA_VERSION,
    STANDARD_NAME,
    TOTAL_TIMESTEPS_REQUESTED,
)
from srpdik.utils.checksum import sha256_file
from srpdik.utils.json_io import dump_json

CHECKPOINT_MANIFEST_VERSION = "mpdik-checkpoint-v6.0.0"
PACKAGE_NAME = "kr810_mpdik_v6"
PACKAGE_VERSION = "6.0.0"
ACTION_SEMANTICS = "absolute_dls_seed"
MPDIK_STEP_SEMANTICS = (
    "DLS-first baseline (discarded on failure); on failure, up to 1000 PPO rescue attempts, each "
    "an absolute-seed PPO action plus one full DLS solve. Rescue's first observation is built "
    "from q_waypoint_start; after each finite rescue failure, q_current is updated to that "
    "attempt's own q_solution to build the next observation. Each individual DLS solve starts "
    "from the absolute seed PPO just produced for that attempt, never from q_waypoint_start "
    "itself and never from the discarded baseline."
)
MPDIK_STEP_PIPELINE = [
    "DLS_baseline_solve_discarded_on_failure",
    "PPO_rescue_absolute_seed_proposal",
    "DLS_full_solve",
    "reward",
    "rescue_or_waypoint_transition",
]

#: ``checkpoint_0051200_steps.zip`` / ``checkpoint_0051200_steps.manifest.json``.
CHECKPOINT_NAME_TEMPLATE = "checkpoint_{steps:07d}_steps"


def checkpoint_basename(global_timestep: int) -> str:
    return CHECKPOINT_NAME_TEMPLATE.format(steps=int(global_timestep))


def manifest_path_for(model_path: Union[str, Path]) -> Path:
    """``<name>.zip`` -> ``<name>.manifest.json`` (never ``<name>.json``)."""
    target = Path(model_path)
    return target.parent / (target.stem + ".manifest.json")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class MPDIKCheckpointManifest:
    """Everything needed to decide whether a checkpoint may be resumed or evaluated."""

    manifest_version: str = CHECKPOINT_MANIFEST_VERSION
    package_name: str = PACKAGE_NAME
    package_version: str = PACKAGE_VERSION
    method: str = METHOD_NAME
    method_version: str = METHOD_VERSION
    kind: str = "checkpoint"

    checkpoint_path: str = ""
    model_filename: str = ""
    model_sha256: str = ""

    # --- schema / semantics ---------------------------------------------------------------
    observation_schema_version: str = OBSERVATION_SCHEMA_VERSION
    observation_dim: int = OBSERVATION_DIM
    action_dim: int = ACTION_DIM
    action_schema_version: str = ACTION_SCHEMA_VERSION
    action_semantics: str = ACTION_SEMANTICS
    reward_schema_version: str = REWARD_SCHEMA_VERSION
    quaternion_convention: str = QUATERNION_CONVENTION
    mpdik_step_semantics: str = MPDIK_STEP_SEMANTICS
    mpdik_step_pipeline: List[str] = field(default_factory=lambda: list(MPDIK_STEP_PIPELINE))
    dls_max_iterations: int = DLS_MAX_ITERATIONS
    dls_full_solve_per_ppo_attempt: bool = True
    max_ppo_attempts_per_failed_waypoint: int = MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT

    # --- the single success standard ------------------------------------------------------
    standard_name: str = STANDARD_NAME
    standard_position_threshold_m: float = DISTANCE_ERROR_THRESHOLD_M
    standard_orientation_threshold_deg: float = ORIENTATION_ERROR_THRESHOLD_DEG
    success_requires_both: bool = True
    comparison_operator: str = "<="

    # --- config identity ------------------------------------------------------------------
    dls_config_hash: str = ""
    standard_config_hash: str = ""
    ppo_config_hash: str = ""
    reward_config_hash: str = ""
    env_config_hash: str = ""
    observation_config_hash: str = ""
    action_config_hash: str = ""

    # --- dataset identity -----------------------------------------------------------------
    dataset_name: str = "KR810_Frozen630_MPDIK_Dataset_v5.0.0"
    dataset_npz_path: str = ""
    dataset_directory: str = ""
    dataset_npz_sha256: str = ""
    dataset_path_source: str = ""
    dataset_selected_by_path: bool = True
    num_trials: int = 630
    waypoints_per_trial: int = 200
    total_waypoints: int = 126000

    # --- rollout geometry -------------------------------------------------------------------
    n_envs: int = 4
    n_steps: int = 512
    rollout_size: int = 2048
    batch_size: int = 1024
    n_epochs: int = 3
    minibatches_per_epoch: int = 2
    optimizer_updates_per_rollout: int = 6

    # --- seed policy --------------------------------------------------------------------------
    reproducibility_seed_locked: int = REPRODUCIBILITY_SEED
    seed_cli_supported: bool = False
    multi_seed_supported: bool = False
    seed_is_dataset_selector: bool = False

    # --- run position ---------------------------------------------------------------------
    total_timesteps_requested: int = TOTAL_TIMESTEPS_REQUESTED
    expected_actual_total_timesteps: int = EXPECTED_ACTUAL_TOTAL_TIMESTEPS
    global_timestep: int = 0
    current_trial_index: Optional[int] = None
    current_waypoint_index: Optional[int] = None
    scheduler_state: Dict[str, Any] = field(default_factory=dict)
    trajectory_failure_transition_policy: str = ""

    # --- provenance / selection --------------------------------------------------------------
    training_timestamp_utc: str = ""
    source_package_hashes: Dict[str, str] = field(default_factory=dict)
    packages: Dict[str, str] = field(default_factory=dict)
    selection: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "MPDIKCheckpointManifest":
        known = set(cls().__dict__)
        unknown = sorted(set(payload) - known)
        if unknown:
            raise CheckpointError(f"MPDIK V6 checkpoint manifest has unknown field(s) {unknown}")
        return cls(**dict(payload))

    @classmethod
    def load(cls, path: Union[str, Path]) -> "MPDIKCheckpointManifest":
        source = Path(path)
        if not source.is_file():
            raise CheckpointError(f"MPDIK checkpoint manifest not found: {source}")
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise CheckpointError(f"corrupt MPDIK checkpoint manifest {source}: {exc}") from exc
        if not isinstance(payload, dict):
            raise CheckpointError(f"MPDIK checkpoint manifest must be a JSON object: {source}")
        return cls.from_dict(payload)

    def save(self, path: Union[str, Path]) -> Path:
        dump_json(path, self.as_dict())
        return Path(path)


def build_manifest_fields(
    config,
    *,
    dataset,
    source_package_hashes: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Collect every config- and dataset-derived manifest field."""
    from srpdik.dls.locked_config import locked_config_hash

    rollout_size = int(config.ppo.n_steps) * int(config.ppo.n_envs)
    minibatches = rollout_size // int(config.ppo.batch_size)
    return {
        "dls_config_hash": locked_config_hash(),
        "standard_config_hash": config.component_hashes["standard"],
        "ppo_config_hash": config.ppo.config_hash,
        "reward_config_hash": config.reward.config_hash,
        "env_config_hash": config.environment.config_hash,
        "observation_config_hash": config.observation.config_hash,
        "action_config_hash": config.action.config_hash,
        "dataset_name": dataset.dataset_directory.name,
        "dataset_npz_path": str(dataset.npz_path),
        "dataset_directory": str(dataset.dataset_directory),
        "dataset_npz_sha256": dataset.npz_sha256,
        "dataset_path_source": dataset.path_source,
        "num_trials": int(config.environment.num_trials),
        "waypoints_per_trial": int(config.environment.waypoints_per_trial),
        "total_waypoints": int(config.environment.num_trials)
        * int(config.environment.waypoints_per_trial),
        "n_envs": int(config.ppo.n_envs),
        "n_steps": int(config.ppo.n_steps),
        "rollout_size": rollout_size,
        "batch_size": int(config.ppo.batch_size),
        "n_epochs": int(config.ppo.n_epochs),
        "minibatches_per_epoch": minibatches,
        "optimizer_updates_per_rollout": minibatches * int(config.ppo.n_epochs),
        "reproducibility_seed_locked": int(config.ppo.seed),
        "dls_max_iterations": int(config.reward.dls_max_iterations),
        "max_ppo_attempts_per_failed_waypoint": int(
            config.ppo.max_ppo_attempts_per_failed_waypoint
        ),
        "total_timesteps_requested": int(config.ppo.total_timesteps_requested),
        "trajectory_failure_transition_policy": config.environment.recovery_policy,
        "source_package_hashes": dict(source_package_hashes or {}),
    }


def save_mpdik_checkpoint(
    model,
    *,
    model_path: Union[str, Path],
    manifest_path: Optional[Union[str, Path]] = None,
    config,
    dataset,
    global_timestep: int,
    total_timesteps_requested: Optional[int] = None,
    kind: str = "checkpoint",
    current_trial_index: Optional[int] = None,
    current_waypoint_index: Optional[int] = None,
    scheduler_state: Optional[Dict[str, Any]] = None,
    source_package_hashes: Optional[Dict[str, str]] = None,
    packages: Optional[Dict[str, str]] = None,
    selection: Optional[Dict[str, Any]] = None,
    notes: Optional[List[str]] = None,
) -> MPDIKCheckpointManifest:
    """Save the SB3 model and write its V5 manifest next to it."""
    model_target = Path(model_path)
    model_target.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(model_target))
    if not model_target.is_file():
        candidate = model_target.with_suffix(".zip")
        if candidate.is_file():
            model_target = candidate
        else:
            raise CheckpointError(f"model save produced no file at {model_target}")

    target_manifest = (
        Path(manifest_path) if manifest_path is not None else manifest_path_for(model_target)
    )

    fields = build_manifest_fields(
        config, dataset=dataset, source_package_hashes=source_package_hashes
    )
    if total_timesteps_requested is not None:
        fields["total_timesteps_requested"] = int(total_timesteps_requested)

    manifest = MPDIKCheckpointManifest(
        kind=kind,
        checkpoint_path=str(model_target),
        model_filename=model_target.name,
        model_sha256=sha256_file(model_target),
        global_timestep=int(global_timestep),
        current_trial_index=(None if current_trial_index is None else int(current_trial_index)),
        current_waypoint_index=(
            None if current_waypoint_index is None else int(current_waypoint_index)
        ),
        scheduler_state=dict(scheduler_state or {}),
        training_timestamp_utc=_utc_now(),
        packages=dict(packages or {}),
        selection=dict(selection or {}),
        notes=list(notes or []),
        **fields,
    )
    manifest.save(target_manifest)
    return manifest


def assert_mpdik_v6_compatible(
    manifest: MPDIKCheckpointManifest,
    *,
    config,
    dataset_npz_sha256: str,
    model_path: Union[str, Path],
    require_ppo_config_match: bool = True,
) -> None:
    """Refuse a checkpoint that does not match this V6 run. Raises ``CheckpointError``.

    Checked, in order: package identity, method/method_version, the single standard, the
    observation schema (dim AND version, so a V5 28-D checkpoint is rejected with an explicit
    "observation schema mismatch" message rather than a generic incompatibility error), the
    action schema, the reward schema, the rescue step semantics, the DLS config, the reward
    config, the Dataset V5 hash, the seed policy, the PPO config, and the model file checksum.
    """
    from srpdik.dls.locked_config import locked_config_hash

    problems: List[str] = []

    if manifest.package_name != PACKAGE_NAME:
        problems.append(f"package_name {manifest.package_name!r} != {PACKAGE_NAME!r}")
    if manifest.manifest_version != CHECKPOINT_MANIFEST_VERSION:
        problems.append(
            f"manifest_version {manifest.manifest_version!r} != {CHECKPOINT_MANIFEST_VERSION!r} "
            f"(a V1-V5 checkpoint is not a V6 checkpoint)"
        )
    if manifest.method != METHOD_NAME:
        problems.append(f"method {manifest.method!r} != {METHOD_NAME!r}")
    if manifest.method_version != METHOD_VERSION:
        problems.append(f"method_version {manifest.method_version!r} != {METHOD_VERSION!r}")

    # --- the single standard ---------------------------------------------------------------
    if manifest.standard_name != STANDARD_NAME:
        problems.append(f"standard_name {manifest.standard_name!r} != {STANDARD_NAME!r}")
    if float(manifest.standard_position_threshold_m) != DISTANCE_ERROR_THRESHOLD_M:
        problems.append(
            f"standard_position_threshold_m {manifest.standard_position_threshold_m} != "
            f"{DISTANCE_ERROR_THRESHOLD_M}"
        )
    if float(manifest.standard_orientation_threshold_deg) != ORIENTATION_ERROR_THRESHOLD_DEG:
        problems.append(
            f"standard_orientation_threshold_deg {manifest.standard_orientation_threshold_deg} != "
            f"{ORIENTATION_ERROR_THRESHOLD_DEG}"
        )
    if manifest.success_requires_both is not True:
        problems.append("success_requires_both must be true")
    if manifest.comparison_operator != "<=":
        problems.append(f"comparison_operator {manifest.comparison_operator!r} != '<='")

    # --- schemas ----------------------------------------------------------------------------
    if int(manifest.observation_dim) != OBSERVATION_DIM:
        problems.append(
            f"observation schema mismatch: checkpoint observation_dim="
            f"{manifest.observation_dim} != this runtime's observation_dim={OBSERVATION_DIM} "
            "(a V1-V5 checkpoint cannot be loaded as a V6 20-D checkpoint)"
        )
    if manifest.observation_schema_version != OBSERVATION_SCHEMA_VERSION:
        problems.append(
            f"observation schema mismatch: checkpoint schema "
            f"{manifest.observation_schema_version!r} != {OBSERVATION_SCHEMA_VERSION!r}"
        )
    if int(manifest.action_dim) != ACTION_DIM:
        problems.append(f"action_dim {manifest.action_dim} != {ACTION_DIM}")
    if manifest.action_schema_version != ACTION_SCHEMA_VERSION:
        problems.append(
            f"action schema {manifest.action_schema_version!r} != {ACTION_SCHEMA_VERSION!r}"
        )
    if manifest.action_semantics != ACTION_SEMANTICS:
        problems.append(f"action_semantics {manifest.action_semantics!r} != {ACTION_SEMANTICS!r}")
    if manifest.reward_schema_version != REWARD_SCHEMA_VERSION:
        problems.append(
            f"reward schema {manifest.reward_schema_version!r} != {REWARD_SCHEMA_VERSION!r}"
        )
    if manifest.quaternion_convention != QUATERNION_CONVENTION:
        problems.append(
            f"quaternion_convention {manifest.quaternion_convention!r} != "
            f"{QUATERNION_CONVENTION!r}"
        )
    if manifest.mpdik_step_semantics != MPDIK_STEP_SEMANTICS:
        problems.append(
            f"mpdik_step_semantics {manifest.mpdik_step_semantics!r} is not the locked V6 "
            "DLS-first rescue semantics"
        )
    if list(manifest.mpdik_step_pipeline) != MPDIK_STEP_PIPELINE:
        problems.append(f"mpdik_step_pipeline {manifest.mpdik_step_pipeline} is not the locked V6 pipeline")
    if manifest.dls_full_solve_per_ppo_attempt is not True:
        problems.append("dls_full_solve_per_ppo_attempt must be true")
    if int(manifest.max_ppo_attempts_per_failed_waypoint) != MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT:
        problems.append(
            f"max_ppo_attempts_per_failed_waypoint {manifest.max_ppo_attempts_per_failed_waypoint} "
            f"!= {MAX_PPO_ATTEMPTS_PER_FAILED_WAYPOINT}"
        )
    if int(manifest.dls_max_iterations) != int(config.reward.dls_max_iterations):
        problems.append(
            f"dls_max_iterations {manifest.dls_max_iterations} != "
            f"{config.reward.dls_max_iterations}"
        )

    # --- config identity ---------------------------------------------------------------------
    expected_dls_hash = locked_config_hash()
    if manifest.dls_config_hash != expected_dls_hash:
        problems.append(
            f"dls config hash {manifest.dls_config_hash[:12]}... != {expected_dls_hash[:12]}..."
        )
    if manifest.standard_config_hash != config.component_hashes["standard"]:
        problems.append("standard config hash mismatch")
    if manifest.reward_config_hash != config.reward.config_hash:
        problems.append(
            f"reward config hash {manifest.reward_config_hash[:12]}... != "
            f"{config.reward.config_hash[:12]}..."
        )
    if manifest.env_config_hash != config.environment.config_hash:
        problems.append(
            f"environment config hash {manifest.env_config_hash[:12]}... != "
            f"{config.environment.config_hash[:12]}..."
        )
    if require_ppo_config_match and manifest.ppo_config_hash != config.ppo.config_hash:
        problems.append(
            f"ppo config hash {manifest.ppo_config_hash[:12]}... != "
            f"{config.ppo.config_hash[:12]}..."
        )

    # --- dataset ------------------------------------------------------------------------------
    if manifest.dataset_npz_sha256 and manifest.dataset_npz_sha256 != dataset_npz_sha256:
        problems.append(
            f"Dataset V5 npz sha256 {manifest.dataset_npz_sha256[:12]}... != "
            f"{dataset_npz_sha256[:12]}... (a different dataset file)"
        )
    if int(manifest.num_trials) != int(config.environment.num_trials):
        problems.append(f"num_trials {manifest.num_trials} != {config.environment.num_trials}")
    if int(manifest.waypoints_per_trial) != int(config.environment.waypoints_per_trial):
        problems.append(
            f"waypoints_per_trial {manifest.waypoints_per_trial} != "
            f"{config.environment.waypoints_per_trial}"
        )

    # --- seed policy ---------------------------------------------------------------------------
    if int(manifest.reproducibility_seed_locked) != int(config.ppo.seed):
        problems.append(
            f"reproducibility_seed_locked {manifest.reproducibility_seed_locked} != "
            f"{config.ppo.seed}"
        )
    if manifest.seed_cli_supported is not False:
        problems.append("seed_cli_supported must be false (V6 exposes no --seed)")
    if manifest.multi_seed_supported is not False:
        problems.append("multi_seed_supported must be false (V6 ships no multi-seed runner)")

    # --- model file ----------------------------------------------------------------------------
    resolved_model = Path(model_path)
    if not resolved_model.is_file():
        problems.append(f"model file not found: {resolved_model}")
    elif manifest.model_sha256:
        actual = sha256_file(resolved_model)
        if actual != manifest.model_sha256:
            problems.append(
                f"model checksum mismatch: {actual[:12]}... != {manifest.model_sha256[:12]}..."
            )

    if problems:
        raise CheckpointError(
            "refusing to load; this checkpoint does not match the kr810_mpdik_v6 runtime:\n  - "
            + "\n  - ".join(problems)
        )


def resolve_checkpoint(path: Union[str, Path]):
    """Resolve a checkpoint path to ``(model_path, manifest_path)``.

    Accepts the model zip itself, the manifest json, or a directory containing
    ``best_model.zip`` / ``final_model.zip``.
    """
    target = Path(path)
    if target.is_dir():
        for preferred in ("best_model.zip", "final_model.zip"):
            candidate = target / preferred
            if candidate.is_file():
                return candidate, manifest_path_for(candidate)
        candidates = sorted(target.glob("*.zip"))
        if len(candidates) != 1:
            raise CheckpointError(
                f"expected exactly one model zip in {target}, found {len(candidates)}"
            )
        return candidates[0], manifest_path_for(candidates[0])
    if target.suffix == ".json":
        manifest = target
        model = target.parent / MPDIKCheckpointManifest.load(target).model_filename
        return model, manifest
    if target.suffix == ".zip":
        return target, manifest_path_for(target)
    raise CheckpointError(f"unrecognized checkpoint path: {target}")


def list_checkpoints(models_dir: Union[str, Path], checkpoints_dir: Union[str, Path]) -> List[Path]:
    """Every evaluable model zip: the periodic checkpoints, then ``final_model.zip``.

    ``best_model.zip`` is deliberately excluded -- it is an output of ranking, not a candidate.
    """
    found: List[Path] = []
    checkpoints = Path(checkpoints_dir)
    if checkpoints.is_dir():
        found.extend(sorted(checkpoints.glob("checkpoint_*_steps.zip")))
    final_model = Path(models_dir) / "final_model.zip"
    if final_model.is_file():
        found.append(final_model)
    return found
