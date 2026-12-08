"""MPDIK checkpoints that carry their own preconditions (mirrors ``srpdik.training.checkpoint``).

A checkpoint is resumable only if its manifest agrees on method, observation schema/dimension,
action semantics, reward schema, PPO config hash, environment config hash, dataset fingerprint
and split. There is no partial match: a legacy SR-PPO-DLS checkpoint (62-D observation, residual
action semantics) is refused outright, and an MPDIK checkpoint can never be resumed by the
legacy SR-PPO trainer either, because the schema/dim/semantics fields never agree.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Union

from srpdik.exceptions import CheckpointError
from srpdik.mpdik_constants import (
    ACTION_DIM,
    ACTION_SCHEMA_VERSION,
    METHOD_NAME,
    METHOD_VERSION,
    OBSERVATION_DIM,
    OBSERVATION_SCHEMA_VERSION,
    REWARD_SCHEMA_VERSION,
)
from srpdik.utils.checksum import sha256_file, sha256_payload
from srpdik.utils.json_io import dump_json

CHECKPOINT_MANIFEST_VERSION = "mpdik-checkpoint-v1.0.0"
ACTION_SEMANTICS = "absolute_joint_target"


@dataclass
class MPDIKCheckpointManifest:
    manifest_version: str = CHECKPOINT_MANIFEST_VERSION
    method: str = METHOD_NAME
    method_version: str = METHOD_VERSION
    kind: str = "checkpoint"
    model_filename: str = ""
    model_sha256: str = ""
    observation_schema_version: str = OBSERVATION_SCHEMA_VERSION
    observation_dim: int = OBSERVATION_DIM
    action_dim: int = ACTION_DIM
    action_schema_version: str = ACTION_SCHEMA_VERSION
    action_semantics: str = ACTION_SEMANTICS
    reward_schema_version: str = REWARD_SCHEMA_VERSION
    ppo_config_hash: str = ""
    env_config_hash: str = ""
    dataset_fingerprint: str = ""
    dataset_version: str = ""
    split: str = ""
    task_mode: str = ""
    seed: int = 0
    global_timestep: int = 0
    packages: Dict[str, str] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "MPDIKCheckpointManifest":
        known = {f for f in cls().__dict__}
        unknown = sorted(set(payload) - known)
        if unknown:
            raise CheckpointError(f"MPDIK checkpoint manifest has unknown field(s) {unknown}")
        return cls(**{key: payload[key] for key in payload})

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


def save_mpdik_checkpoint(
    model,
    *,
    model_path: Union[str, Path],
    manifest_path: Union[str, Path],
    ppo_config_hash: str,
    env_config_hash: str,
    dataset_fingerprint: str,
    dataset_version: str,
    split: str,
    task_mode: str,
    seed: int,
    global_timestep: int,
    kind: str = "checkpoint",
    packages: Optional[Dict[str, str]] = None,
    notes: Optional[List[str]] = None,
) -> MPDIKCheckpointManifest:
    model_target = Path(model_path)
    model_target.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(model_target))
    if not model_target.is_file():
        candidate = model_target.with_suffix(".zip")
        if candidate.is_file():
            model_target = candidate
        else:
            raise CheckpointError(f"model save produced no file at {model_target}")

    manifest = MPDIKCheckpointManifest(
        kind=kind,
        model_filename=model_target.name,
        model_sha256=sha256_file(model_target),
        ppo_config_hash=ppo_config_hash,
        env_config_hash=env_config_hash,
        dataset_fingerprint=dataset_fingerprint,
        dataset_version=dataset_version,
        split=split,
        task_mode=task_mode,
        seed=int(seed),
        global_timestep=int(global_timestep),
        packages=dict(packages or {}),
        notes=list(notes or []),
    )
    manifest.save(manifest_path)
    return manifest


def assert_mpdik_resumable(
    manifest: MPDIKCheckpointManifest,
    *,
    ppo_config_hash: str,
    dataset_fingerprint: str,
    dataset_version: str,
    split: str,
    model_path: Union[str, Path],
    require_config_match: bool = True,
) -> None:
    """Refuse a resume whose artifacts do not match this MPDIK run. Raises ``CheckpointError``.

    This is also the guard against loading a legacy SR-PPO-DLS 62-D/residual checkpoint: such a
    manifest (``srpdik.training.checkpoint.CheckpointManifest``) never declares
    ``method == "MPDIK-PPO-DLS"``, ``observation_dim == 18``, or ``action_semantics ==
    "absolute_joint_target"``, so the very first checks below already refuse it.
    """
    problems: List[str] = []

    if manifest.method != METHOD_NAME:
        problems.append(f"method {manifest.method!r} != {METHOD_NAME!r}")
    if manifest.observation_schema_version != OBSERVATION_SCHEMA_VERSION:
        problems.append(
            f"observation schema {manifest.observation_schema_version!r} != "
            f"{OBSERVATION_SCHEMA_VERSION!r}"
        )
    if int(manifest.observation_dim) != OBSERVATION_DIM:
        problems.append(f"observation_dim {manifest.observation_dim} != {OBSERVATION_DIM}")
    if int(manifest.action_dim) != ACTION_DIM:
        problems.append(f"action_dim {manifest.action_dim} != {ACTION_DIM}")
    if manifest.action_semantics != ACTION_SEMANTICS:
        problems.append(f"action_semantics {manifest.action_semantics!r} != {ACTION_SEMANTICS!r}")
    if manifest.reward_schema_version != REWARD_SCHEMA_VERSION:
        problems.append(
            f"reward schema {manifest.reward_schema_version!r} != {REWARD_SCHEMA_VERSION!r}"
        )

    if manifest.split != split:
        problems.append(f"split {manifest.split!r} != {split!r}")
    if manifest.dataset_fingerprint and manifest.dataset_fingerprint != dataset_fingerprint:
        problems.append(
            f"dataset fingerprint {manifest.dataset_fingerprint[:12]}... != {dataset_fingerprint[:12]}..."
        )
    if manifest.dataset_version and manifest.dataset_version != dataset_version:
        problems.append(f"dataset version {manifest.dataset_version!r} != {dataset_version!r}")

    if require_config_match and manifest.ppo_config_hash != ppo_config_hash:
        problems.append(
            f"ppo config hash {manifest.ppo_config_hash[:12]}... != {ppo_config_hash[:12]}..."
        )

    resolved_model = Path(model_path)
    if not resolved_model.is_file():
        problems.append(f"model file not found: {resolved_model}")
    elif manifest.model_sha256:
        actual = sha256_file(resolved_model)
        if actual != manifest.model_sha256:
            problems.append(f"model checksum mismatch: {actual[:12]}... != {manifest.model_sha256[:12]}...")

    if problems:
        raise CheckpointError(
            "refusing to resume; the MPDIK checkpoint does not match this run:\n  - "
            + "\n  - ".join(problems)
        )
