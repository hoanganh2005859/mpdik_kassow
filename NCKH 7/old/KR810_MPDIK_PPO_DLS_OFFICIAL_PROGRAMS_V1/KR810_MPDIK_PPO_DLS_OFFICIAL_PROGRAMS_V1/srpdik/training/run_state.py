"""Run directory layout, the shared run clock, and the run/seed/source manifests.

Every artifact a run produces lands under one output root with a fixed layout, so a checkpoint
can always be located from the run directory alone:

    <output>/
        models/          checkpoint_<steps>.zip, best_model.zip, final_model.zip
        normalization/   observation_stats.npz, normalization_manifest.json
        configs/         resolved_config.json
        metadata/        run_manifest.json, seed_manifest.json, package_versions.txt,
                         source_state.json
        logs/            training_metrics.csv, evaluation_history.csv, episode_samples.csv,
                         safety_metrics.csv, action_metrics.csv, step_metrics.csv
        curriculum/      curriculum_state.json

The **run clock** is the one piece of mutable shared state in the training stack. The environment
wrapper needs the current global timestep, stage and phase to stamp a log row, but it must not
reach into the SB3 model to get them -- so the callback pushes them into a small object the
wrapper reads. It carries no training state of its own: losing it would cost log labels, not
progress.
"""

import platform
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Union

from srpdik.constants import (
    ACTION_DIM,
    ACTION_SCHEMA_VERSION,
    METHOD_VERSION,
    OBSERVATION_DIM,
    OBSERVATION_SCHEMA_VERSION,
)
from srpdik.paths import project_root
from srpdik.utils.json_io import dump_json

PHASE_TRAIN = "train"
PHASE_EVAL = "eval"

_TRACKED_PACKAGES = (
    "numpy",
    "torch",
    "stable_baselines3",
    "gymnasium",
    "mujoco",
    "cloudpickle",
)


@dataclass
class RunClock:
    """Mutable labels the environment wrapper stamps onto every log row."""

    global_timestep: int = 0
    stage_id: str = ""
    stage_local_timestep: int = 0
    episode_index: int = 0
    phase: str = PHASE_TRAIN
    policy_inference_time_ms: float = 0.0

    def as_labels(self) -> dict:
        return {
            "global_timestep": self.global_timestep,
            "stage_id": self.stage_id,
            "stage_local_timestep": self.stage_local_timestep,
            "episode_index": self.episode_index,
            "phase": self.phase,
        }


@dataclass
class RunDirectories:
    """The resolved artifact layout for one run."""

    root: Path
    models: Path
    normalization: Path
    configs: Path
    metadata: Path
    logs: Path
    curriculum: Path

    @classmethod
    def create(cls, output_root: Union[str, Path]) -> "RunDirectories":
        root = Path(output_root).resolve()
        directories = cls(
            root=root,
            models=root / "models",
            normalization=root / "normalization",
            configs=root / "configs",
            metadata=root / "metadata",
            logs=root / "logs",
            curriculum=root / "curriculum",
        )
        for path in directories.all_paths():
            path.mkdir(parents=True, exist_ok=True)
        return directories

    def all_paths(self) -> List[Path]:
        return [
            self.root,
            self.models,
            self.normalization,
            self.configs,
            self.metadata,
            self.logs,
            self.curriculum,
        ]

    # ---- well-known artifact paths -------------------------------------------------

    @property
    def resolved_config_path(self) -> Path:
        return self.configs / "resolved_config.json"

    @property
    def run_manifest_path(self) -> Path:
        return self.metadata / "run_manifest.json"

    @property
    def seed_manifest_path(self) -> Path:
        return self.metadata / "seed_manifest.json"

    @property
    def package_versions_path(self) -> Path:
        return self.metadata / "package_versions.txt"

    @property
    def source_state_path(self) -> Path:
        return self.metadata / "source_state.json"

    @property
    def curriculum_state_path(self) -> Path:
        return self.curriculum / "curriculum_state.json"

    @property
    def best_model_path(self) -> Path:
        return self.models / "best_model.zip"

    @property
    def final_model_path(self) -> Path:
        return self.models / "final_model.zip"

    def checkpoint_path(self, steps: int) -> Path:
        return self.models / f"checkpoint_{int(steps)}.zip"

    def checkpoint_manifest_path(self, steps: int) -> Path:
        return self.models / f"checkpoint_{int(steps)}.manifest.json"

    def existing_checkpoints(self) -> List[Path]:
        """Checkpoints in ascending step order."""

        def step_of(path: Path) -> int:
            try:
                return int(path.stem.split("_")[-1])
            except ValueError:
                return -1

        return sorted(
            (p for p in self.models.glob("checkpoint_*.zip") if step_of(p) >= 0), key=step_of
        )

    def latest_checkpoint(self) -> Optional[Path]:
        checkpoints = self.existing_checkpoints()
        return checkpoints[-1] if checkpoints else None

    def is_occupied(self) -> bool:
        """True when this directory already holds run artifacts (guards accidental overwrite)."""
        if not self.root.exists():
            return False
        markers = [
            self.resolved_config_path,
            self.run_manifest_path,
            self.final_model_path,
            self.curriculum_state_path,
        ]
        return any(marker.exists() for marker in markers) or bool(self.existing_checkpoints())


def package_versions() -> Dict[str, str]:
    """Installed versions of every package whose behavior a checkpoint depends on."""
    import importlib

    versions: Dict[str, str] = {"python": platform.python_version()}
    for name in _TRACKED_PACKAGES:
        try:
            module = importlib.import_module(name)
            versions[name] = str(getattr(module, "__version__", "unknown"))
        except ImportError:
            versions[name] = "not installed"
    return versions


def write_package_versions(path: Union[str, Path]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{name}=={version}" for name, version in sorted(package_versions().items())]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def source_state() -> dict:
    """Git identity of the source tree, recorded so a run can be traced back to its code.

    A dirty tree is reported as such rather than silently accepted -- a checkpoint produced from
    uncommitted code is still valid, but it must not be mistaken for one produced from a commit.
    """
    root = project_root()
    state = {
        "project_root": str(root),
        "method_version": METHOD_VERSION,
        "commit": None,
        "branch": None,
        "dirty": None,
        "git_available": False,
    }
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if commit.returncode != 0:
            return state
        state["git_available"] = True
        state["commit"] = commit.stdout.strip()

        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        state["branch"] = branch.stdout.strip() or None

        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        state["dirty"] = bool(status.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return state
    return state


def seed_manifest(base_seed: int, *, ppo_seed: int, evaluation_seed: int, sampler_seed: int) -> dict:
    """Every seed the run depends on, in one place."""
    return {
        "base_seed": int(base_seed),
        "ppo_seed": int(ppo_seed),
        "sampler_seed": int(sampler_seed),
        "evaluation_seed": int(evaluation_seed),
        "python_hash_seed": sys.flags.hash_randomization,
    }


def write_run_manifest(
    path: Union[str, Path],
    *,
    command: List[str],
    dataset_root: Union[str, Path],
    dataset_fingerprint: str,
    dataset_version: str,
    split: str,
    config_hash: str,
    env_config_name: str,
    env_component_hashes: Dict[str, str],
    curriculum_hash: str,
    ppo_hash: str,
    sampler_summary: dict,
    seeds: dict,
    extra: Optional[dict] = None,
) -> Path:
    """Write ``run_manifest.json``: the full identity of what was trained, on what."""
    payload = {
        "method_version": METHOD_VERSION,
        "command": list(command),
        "dataset": {
            "root": str(dataset_root),
            "fingerprint": dataset_fingerprint,
            "version": dataset_version,
            "split": split,
        },
        "schema": {
            "observation_schema_version": OBSERVATION_SCHEMA_VERSION,
            "observation_dim": OBSERVATION_DIM,
            "action_schema_version": ACTION_SCHEMA_VERSION,
            "action_dim": ACTION_DIM,
        },
        "config": {
            "training_config_hash": config_hash,
            "env_config": env_config_name,
            "env_component_hashes": dict(env_component_hashes),
            "curriculum_hash": curriculum_hash,
            "ppo_hash": ppo_hash,
        },
        "sampler": dict(sampler_summary),
        "seeds": dict(seeds),
        "packages": package_versions(),
        "source_state": source_state(),
    }
    if extra:
        payload.update(extra)
    dump_json(path, payload)
    return Path(path)
