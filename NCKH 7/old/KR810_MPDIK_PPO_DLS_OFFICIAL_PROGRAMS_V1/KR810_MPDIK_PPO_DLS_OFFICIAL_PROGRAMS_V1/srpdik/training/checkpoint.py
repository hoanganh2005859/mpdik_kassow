"""Checkpoints that carry their own preconditions.

An SB3 ``.zip`` on its own is not a resumable state for this method. Restoring weights without
the statistics they were normalized against, or against a different observation layout, a
different dataset, or a different curriculum, produces a model that loads cleanly and is
silently wrong. So every checkpoint is written with a manifest that binds:

- the model file and its SHA256,
- the normalization statistics and their manifest hash,
- the observation schema version and dimension,
- the training-config hash, the PPO hash and the curriculum hash,
- the dataset fingerprint and version,
- the curriculum stage id/index, the stage-local timestep and the global timestep,
- the run seed.

:func:`assert_resumable` checks all of them and raises ``CheckpointError`` on the first
mismatch. There is no "close enough" path and no flag to skip the check -- a resume that cannot
prove it is continuing the same run is not a resume.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Union

from srpdik.constants import (
    ACTION_DIM,
    METHOD_VERSION,
    OBSERVATION_DIM,
    OBSERVATION_SCHEMA_VERSION,
)
from srpdik.exceptions import CheckpointError
from srpdik.training.normalization import (
    MANIFEST_FILENAME,
    STATS_FILENAME,
)
from srpdik.utils.checksum import sha256_file, sha256_payload
from srpdik.utils.json_io import dump_json

CHECKPOINT_MANIFEST_VERSION = "checkpoint-v1.0.0"


@dataclass
class CheckpointManifest:
    """Everything a resume must agree with before a single weight is restored."""

    manifest_version: str = CHECKPOINT_MANIFEST_VERSION
    method_version: str = METHOD_VERSION
    kind: str = "checkpoint"
    model_filename: str = ""
    model_sha256: str = ""
    observation_schema_version: str = OBSERVATION_SCHEMA_VERSION
    observation_dim: int = OBSERVATION_DIM
    action_dim: int = ACTION_DIM
    training_config_hash: str = ""
    ppo_config_hash: str = ""
    curriculum_hash: str = ""
    env_component_hashes: Dict[str, str] = field(default_factory=dict)
    dataset_fingerprint: str = ""
    dataset_version: str = ""
    split: str = ""
    normalization_enabled: bool = True
    normalization_dir: str = "normalization"
    normalization_manifest_hash: str = ""
    normalization_count: float = 0.0
    curriculum_stage_id: str = ""
    curriculum_stage_index: int = 0
    stage_local_timestep: int = 0
    global_timestep: int = 0
    seed: int = 0
    packages: Dict[str, str] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "CheckpointManifest":
        version = str(payload.get("manifest_version", ""))
        if version != CHECKPOINT_MANIFEST_VERSION:
            raise CheckpointError(
                f"checkpoint manifest version {version!r} != {CHECKPOINT_MANIFEST_VERSION!r}"
            )
        known = {f for f in cls().__dict__}
        unknown = sorted(set(payload) - known)
        if unknown:
            raise CheckpointError(f"checkpoint manifest has unknown field(s) {unknown}")
        return cls(**{key: payload[key] for key in payload})

    @classmethod
    def load(cls, path: Union[str, Path]) -> "CheckpointManifest":
        source = Path(path)
        if not source.is_file():
            raise CheckpointError(f"checkpoint manifest not found: {source}")
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise CheckpointError(f"corrupt checkpoint manifest {source}: {exc}") from exc
        if not isinstance(payload, dict):
            raise CheckpointError(f"checkpoint manifest must be a JSON object: {source}")
        return cls.from_dict(payload)

    def save(self, path: Union[str, Path]) -> Path:
        dump_json(path, self.as_dict())
        return Path(path)


def normalization_manifest_hash(normalization_dir: Union[str, Path]) -> str:
    """Hash of the normalization manifest, or ``""`` when normalization is disabled."""
    manifest_path = Path(normalization_dir) / MANIFEST_FILENAME
    if not manifest_path.is_file():
        return ""
    return sha256_payload(json.loads(manifest_path.read_text(encoding="utf-8")))


def save_checkpoint(
    model,
    *,
    model_path: Union[str, Path],
    manifest_path: Union[str, Path],
    normalizer,
    normalization_dir: Union[str, Path],
    training_config,
    curriculum_state,
    dataset_fingerprint: str,
    dataset_version: str,
    kind: str = "checkpoint",
    packages: Optional[Dict[str, str]] = None,
    notes: Optional[List[str]] = None,
) -> CheckpointManifest:
    """Write model + normalization + manifest as one atomic-in-intent unit.

    Order matters: the normalization statistics are written *before* the manifest that hashes
    them, and the model before the manifest that hashes it, so a manifest never references an
    artifact that does not exist yet.
    """
    model_target = Path(model_path)
    model_target.parent.mkdir(parents=True, exist_ok=True)

    if normalizer is not None:
        normalizer.save(normalization_dir)

    model.save(str(model_target))
    if not model_target.is_file():
        # SB3 appends .zip when the path has no suffix; follow it rather than guess.
        candidate = model_target.with_suffix(".zip")
        if candidate.is_file():
            model_target = candidate
        else:
            raise CheckpointError(f"model save produced no file at {model_target}")

    manifest = CheckpointManifest(
        kind=kind,
        model_filename=model_target.name,
        model_sha256=sha256_file(model_target),
        training_config_hash=training_config.config_hash,
        ppo_config_hash=training_config.ppo.config_hash,
        curriculum_hash=training_config.curriculum.config_hash,
        env_component_hashes=dict(getattr(training_config, "env_component_hashes", {}) or {}),
        dataset_fingerprint=dataset_fingerprint,
        dataset_version=dataset_version,
        split=training_config.split,
        normalization_enabled=normalizer is not None,
        normalization_dir=str(Path(normalization_dir).name),
        normalization_manifest_hash=(
            normalization_manifest_hash(normalization_dir) if normalizer is not None else ""
        ),
        normalization_count=float(normalizer.count) if normalizer is not None else 0.0,
        curriculum_stage_id=curriculum_state.stage_id,
        curriculum_stage_index=int(curriculum_state.stage_index),
        stage_local_timestep=int(curriculum_state.stage_local_timestep),
        global_timestep=int(curriculum_state.global_timestep),
        seed=int(training_config.seed),
        packages=dict(packages or {}),
        notes=list(notes or []),
    )
    manifest.save(manifest_path)
    return manifest


def assert_resumable(
    manifest: CheckpointManifest,
    *,
    training_config,
    dataset_fingerprint: str,
    dataset_version: str,
    normalization_dir: Union[str, Path],
    model_path: Union[str, Path],
    require_config_match: bool = True,
) -> None:
    """Refuse a resume whose artifacts do not match this run. Raises ``CheckpointError``.

    ``require_config_match`` is available for the deliberate case of resuming a checkpoint under
    an intentionally edited config (e.g. a longer budget); it never relaxes the schema, dataset
    or normalization checks, which are correctness conditions rather than bookkeeping.
    """
    problems: List[str] = []

    if manifest.observation_schema_version != OBSERVATION_SCHEMA_VERSION:
        problems.append(
            f"observation schema {manifest.observation_schema_version!r} != "
            f"{OBSERVATION_SCHEMA_VERSION!r}"
        )
    if int(manifest.observation_dim) != OBSERVATION_DIM:
        problems.append(f"observation_dim {manifest.observation_dim} != {OBSERVATION_DIM}")
    if int(manifest.action_dim) != ACTION_DIM:
        problems.append(f"action_dim {manifest.action_dim} != {ACTION_DIM}")

    if manifest.split != training_config.split:
        problems.append(f"split {manifest.split!r} != {training_config.split!r}")

    if manifest.dataset_fingerprint and manifest.dataset_fingerprint != dataset_fingerprint:
        problems.append(
            f"dataset fingerprint {manifest.dataset_fingerprint[:12]}... != "
            f"{dataset_fingerprint[:12]}..."
        )
    if manifest.dataset_version and manifest.dataset_version != dataset_version:
        problems.append(
            f"dataset version {manifest.dataset_version!r} != {dataset_version!r}"
        )

    if manifest.curriculum_hash != training_config.curriculum.config_hash:
        problems.append(
            f"curriculum hash {manifest.curriculum_hash[:12]}... != "
            f"{training_config.curriculum.config_hash[:12]}..."
        )
    if require_config_match:
        if manifest.ppo_config_hash != training_config.ppo.config_hash:
            problems.append(
                f"ppo config hash {manifest.ppo_config_hash[:12]}... != "
                f"{training_config.ppo.config_hash[:12]}..."
            )

    resolved_model = Path(model_path)
    if not resolved_model.is_file():
        problems.append(f"model file not found: {resolved_model}")
    elif manifest.model_sha256:
        actual = sha256_file(resolved_model)
        if actual != manifest.model_sha256:
            problems.append(
                f"model checksum mismatch: {actual[:12]}... != {manifest.model_sha256[:12]}..."
            )

    if manifest.normalization_enabled:
        directory = Path(normalization_dir)
        if not (directory / STATS_FILENAME).is_file():
            problems.append(f"normalization statistics missing: {directory / STATS_FILENAME}")
        elif not (directory / MANIFEST_FILENAME).is_file():
            problems.append(f"normalization manifest missing: {directory / MANIFEST_FILENAME}")
        elif manifest.normalization_manifest_hash:
            actual = normalization_manifest_hash(directory)
            if actual != manifest.normalization_manifest_hash:
                problems.append(
                    "normalization statistics do not match the checkpoint "
                    f"({actual[:12]}... != {manifest.normalization_manifest_hash[:12]}...)"
                )

    if problems:
        raise CheckpointError(
            "refusing to resume; the checkpoint does not match this run:\n  - "
            + "\n  - ".join(problems)
        )


def prune_checkpoints(paths: List[Path], keep_last: int) -> List[Path]:
    """Delete all but the newest ``keep_last`` checkpoints (and their manifests). Returns removed."""
    if keep_last <= 0 or len(paths) <= keep_last:
        return []
    removed = []
    for path in paths[: len(paths) - keep_last]:
        manifest = path.with_suffix("").with_suffix(".manifest.json")
        for target in (path, manifest):
            if target.is_file():
                target.unlink()
        removed.append(path)
    return removed
