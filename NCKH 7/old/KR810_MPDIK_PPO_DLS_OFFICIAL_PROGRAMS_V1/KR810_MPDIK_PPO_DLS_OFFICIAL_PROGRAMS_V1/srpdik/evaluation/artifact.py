"""Trained-artifact loader and validator.

Takes a Kaggle training export -- either the ZIP itself or an already-unpacked directory -- and
re-derives its identity from its own bytes. Nothing is taken from the filename, from a caller's
description, or from a single "authoritative" field: where an artifact records the same fact more
than once, every copy is read and disagreements are reported rather than silently resolved.

What it establishes, in order:

1. **File integrity.** SHA256 of the ZIP, ``testzip()``, and a path safety screen (absolute paths,
   ``..`` traversal, drive letters, control characters) before a single member is extracted.
2. **Structure.** Which seeds are present, which curriculum stages ran, how many timesteps, which
   model archives exist.
3. **Checkpoint selection.** A documented priority order, refusing rather than guessing.
4. **Normalization pairing.** The observation normalizer that a checkpoint was written with, matched
   by the training stack's own ``normalization_manifest_hash``. A mismatch is a **refusal**: a
   policy evaluated under statistics it was not trained with produces numbers that mean nothing.
5. **Execution shape.** Declared vs resolved vs effective ``n_envs``, derived independently from the
   training logs; duplicate ``global_timestep`` rows and the vector-env ``episode_index`` aliasing
   they cause are detected and reported.

Everything is reported, nothing is repaired. The loader's job is to hand the evaluator a
checkpoint it can trust and a manifest describing exactly what that checkpoint is.
"""

import collections
import csv
import io
import json
import os
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from srpdik.constants import ACTION_DIM, OBSERVATION_DIM, OBSERVATION_SCHEMA_VERSION
from srpdik.exceptions import CheckpointError, SRPDIKError
from srpdik.training.checkpoint import CheckpointManifest, normalization_manifest_hash
from srpdik.training.normalization import MANIFEST_FILENAME, STATS_FILENAME
from srpdik.utils.checksum import sha256_file
from srpdik.utils.json_io import load_json

#: Selection reasons, in the priority order the loader tries them.
SELECTION_EXPLICIT = "explicit_checkpoint"
SELECTION_STAGE_FINAL = "stage_final_checkpoint"
SELECTION_FINAL_MODEL = "final_model"
SELECTION_BEST_MODEL = "best_model"

CHECKPOINT_PRIORITY = (
    SELECTION_EXPLICIT,
    SELECTION_STAGE_FINAL,
    SELECTION_FINAL_MODEL,
    SELECTION_BEST_MODEL,
)

_CHECKPOINT_STEP_RE = re.compile(r"^checkpoint_(\d+)$")

#: Members whose presence marks a directory as a per-seed training output.
SEED_DIR_MARKERS = ("run_state.json", "resume_manifest.json", "latest_checkpoint.json")


class ArtifactError(SRPDIKError):
    """Raised when a trained artifact is unreadable, unsafe, incomplete or self-inconsistent."""


# ---------------------------------------------------------------------------------------
# ZIP integrity
# ---------------------------------------------------------------------------------------


@dataclass
class ZipIntegrityReport:
    """Result of screening an artifact ZIP before anything is extracted."""

    is_zip: bool
    path: str
    sha256: str = ""
    size_bytes: int = 0
    testzip_ok: bool = True
    first_bad_member: Optional[str] = None
    member_count: int = 0
    file_count: int = 0
    dir_count: int = 0
    uncompressed_bytes: int = 0
    empty_files: List[str] = field(default_factory=list)
    duplicate_names: Dict[str, int] = field(default_factory=dict)
    unsafe_paths: List[Dict[str, str]] = field(default_factory=list)
    top_level_roots: Dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.testzip_ok and not self.unsafe_paths and not self.duplicate_names

    def as_dict(self) -> dict:
        return {
            "is_zip": self.is_zip,
            "path": self.path,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "testzip_ok": self.testzip_ok,
            "first_bad_member": self.first_bad_member,
            "member_count": self.member_count,
            "file_count": self.file_count,
            "dir_count": self.dir_count,
            "uncompressed_bytes": self.uncompressed_bytes,
            "empty_files": sorted(self.empty_files),
            "duplicate_names": dict(self.duplicate_names),
            "unsafe_paths": list(self.unsafe_paths),
            "top_level_roots": dict(self.top_level_roots),
            "ok": self.ok,
        }


def _classify_unsafe_member(name: str) -> List[str]:
    """Every reason a ZIP member name is unsafe to extract. Empty list means safe."""
    problems: List[str] = []
    if name.startswith("/") or name.startswith("\\"):
        problems.append("absolute_path")
    normalized = name.replace("\\", "/")
    if ".." in normalized.split("/"):
        problems.append("parent_traversal")
    if re.match(r"^[A-Za-z]:", name):
        problems.append("drive_letter")
    if "\\" in name:
        problems.append("backslash_separator")
    if any(ord(character) < 32 for character in name):
        problems.append("control_character")
    if name != name.strip():
        problems.append("surrounding_whitespace")
    return problems


def inspect_artifact_zip(path: Union[str, Path]) -> ZipIntegrityReport:
    """Hash, CRC-check and path-screen an artifact ZIP without extracting it."""
    zip_path = Path(path)
    report = ZipIntegrityReport(is_zip=True, path=str(zip_path))
    if not zip_path.is_file():
        raise ArtifactError(f"artifact ZIP not found: {zip_path}")
    report.sha256 = sha256_file(zip_path)
    report.size_bytes = zip_path.stat().st_size

    try:
        archive = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile as exc:
        raise ArtifactError(f"not a readable ZIP archive: {zip_path} ({exc})") from exc

    with archive:
        bad = archive.testzip()
        report.testzip_ok = bad is None
        report.first_bad_member = bad
        infos = archive.infolist()
        report.member_count = len(infos)
        files = [info for info in infos if not info.is_dir()]
        report.file_count = len(files)
        report.dir_count = len(infos) - len(files)
        report.uncompressed_bytes = sum(info.file_size for info in files)
        report.empty_files = [info.filename for info in files if info.file_size == 0]

        counts = collections.Counter(info.filename for info in files)
        report.duplicate_names = {name: n for name, n in counts.items() if n > 1}

        for info in infos:
            for problem in _classify_unsafe_member(info.filename):
                report.unsafe_paths.append({"member": info.filename, "problem": problem})

        report.top_level_roots = dict(
            collections.Counter(
                info.filename.replace("\\", "/").split("/")[0] for info in infos
            )
        )
    return report


def _safe_extract(zip_path: Path, destination: Path, report: ZipIntegrityReport) -> None:
    if not report.testzip_ok:
        raise ArtifactError(
            f"refusing to extract {zip_path}: CRC failure at member "
            f"{report.first_bad_member!r}"
        )
    if report.unsafe_paths:
        preview = ", ".join(
            f"{item['member']!r} ({item['problem']})" for item in report.unsafe_paths[:5]
        )
        raise ArtifactError(
            f"refusing to extract {zip_path}: {len(report.unsafe_paths)} unsafe member path(s): "
            f"{preview}"
        )
    destination.mkdir(parents=True, exist_ok=True)
    resolved_root = destination.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            target = (destination / info.filename).resolve()
            # Belt-and-braces: even after the name screen, verify the resolved path stays inside.
            if resolved_root not in target.parents and target != resolved_root:
                raise ArtifactError(
                    f"refusing to extract {info.filename!r}: resolves outside the extraction root"
                )
        archive.extractall(destination)


# ---------------------------------------------------------------------------------------
# Structure discovery
# ---------------------------------------------------------------------------------------


@dataclass
class ModelArchive:
    """One SB3 ``.zip`` inside an artifact, plus whatever manifest sits beside it."""

    name: str
    path: Path
    sha256: str
    size_bytes: int
    manifest_path: Optional[Path] = None
    manifest: Optional[CheckpointManifest] = None
    manifest_sha256_matches: Optional[bool] = None
    global_timestep: Optional[int] = None
    stage_id: str = ""
    stage_index: Optional[int] = None
    stage_local_timestep: Optional[int] = None
    kind: str = ""
    normalization_manifest_hash: str = ""
    normalization_count: Optional[float] = None
    checkpoint_step: Optional[int] = None

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "path": str(self.path),
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "manifest_path": str(self.manifest_path) if self.manifest_path else None,
            "manifest_present": self.manifest is not None,
            "manifest_sha256_matches": self.manifest_sha256_matches,
            "global_timestep": self.global_timestep,
            "stage_id": self.stage_id,
            "stage_index": self.stage_index,
            "stage_local_timestep": self.stage_local_timestep,
            "kind": self.kind,
            "normalization_manifest_hash": self.normalization_manifest_hash,
            "normalization_count": self.normalization_count,
            "checkpoint_step": self.checkpoint_step,
        }


@dataclass
class NEnvsReport:
    """Declared vs resolved vs effective parallel-environment count.

    ``declared`` comes from the pre-override seed config, ``resolved`` from the config the training
    stack itself labels authoritative, and ``effective`` is re-derived from the training logs --
    from the ``global_timestep`` stride between PPO update rows divided by ``n_steps``. When the
    three disagree, ``effective`` is what actually ran.
    """

    declared: Optional[int] = None
    resolved: Optional[int] = None
    effective: Optional[int] = None
    effective_evidence: str = ""
    n_steps: Optional[int] = None
    rollout_buffer_size: Optional[int] = None
    num_rollouts: Optional[int] = None
    n_updates: Optional[int] = None
    minibatch_gradient_steps: Optional[int] = None

    @property
    def mismatch(self) -> bool:
        present = [v for v in (self.declared, self.resolved, self.effective) if v is not None]
        return len(set(present)) > 1

    def as_dict(self) -> dict:
        return {
            "declared": self.declared,
            "resolved": self.resolved,
            "effective": self.effective,
            "effective_evidence": self.effective_evidence,
            "n_steps": self.n_steps,
            "rollout_buffer_size": self.rollout_buffer_size,
            "num_rollouts": self.num_rollouts,
            "n_updates": self.n_updates,
            "minibatch_gradient_steps": self.minibatch_gradient_steps,
            "mismatch": self.mismatch,
        }


@dataclass
class TimestepReport:
    """Timestep accounting, plus the duplicate/aliasing findings that follow from n_envs > 1."""

    total_timesteps: Optional[int] = None
    sources: Dict[str, Optional[int]] = field(default_factory=dict)
    sources_agree: bool = True
    step_metrics_rows: Optional[int] = None
    unique_global_timesteps: Optional[int] = None
    duplicate_global_timesteps: int = 0
    max_rows_per_global_timestep: Optional[int] = None
    episode_index_aliased: bool = False
    alias_warning: str = ""

    def as_dict(self) -> dict:
        return {
            "total_timesteps": self.total_timesteps,
            "sources": dict(self.sources),
            "sources_agree": self.sources_agree,
            "step_metrics_rows": self.step_metrics_rows,
            "unique_global_timesteps": self.unique_global_timesteps,
            "duplicate_global_timesteps": self.duplicate_global_timesteps,
            "max_rows_per_global_timestep": self.max_rows_per_global_timestep,
            "episode_index_aliased": self.episode_index_aliased,
            "alias_warning": self.alias_warning,
        }


@dataclass
class SeedArtifact:
    """One seed's training output inside an artifact."""

    seed: int
    root: Path
    run_state: Dict[str, object] = field(default_factory=dict)
    resume_manifest: Dict[str, object] = field(default_factory=dict)
    latest_checkpoint: Dict[str, object] = field(default_factory=dict)
    curriculum_state: Dict[str, object] = field(default_factory=dict)
    resolved_config: Dict[str, object] = field(default_factory=dict)
    seed_config: Dict[str, object] = field(default_factory=dict)
    run_manifest: Dict[str, object] = field(default_factory=dict)
    training_result: Dict[str, object] = field(default_factory=dict)
    models: List[ModelArchive] = field(default_factory=list)
    normalization_dir: Optional[Path] = None
    normalization_hash: str = ""
    normalization_count: Optional[float] = None
    completed_stages: Tuple[str, ...] = ()
    stage_budgets: Dict[str, int] = field(default_factory=dict)
    stage_horizons: Dict[str, int] = field(default_factory=dict)
    max_stage: Optional[int] = None
    budget_scale: Optional[float] = None
    device: str = ""
    resume: Optional[bool] = None
    curriculum_status: str = ""
    dataset_fingerprint: str = ""
    dataset_version: str = ""
    env_component_hashes: Dict[str, str] = field(default_factory=dict)
    observation_dim: Optional[int] = None
    observation_schema_version: str = ""
    n_envs: NEnvsReport = field(default_factory=NEnvsReport)
    timesteps: TimestepReport = field(default_factory=TimestepReport)
    source_commit: Optional[str] = None
    warnings: List[str] = field(default_factory=list)

    def model_by_name(self, name: str) -> Optional[ModelArchive]:
        for archive in self.models:
            if archive.name == name:
                return archive
        return None

    def as_dict(self) -> dict:
        return {
            "seed": self.seed,
            "root": str(self.root),
            "completed_stages": list(self.completed_stages),
            "stage_budgets": dict(self.stage_budgets),
            "stage_horizons": dict(self.stage_horizons),
            "max_stage": self.max_stage,
            "budget_scale": self.budget_scale,
            "device": self.device,
            "resume": self.resume,
            "curriculum_status": self.curriculum_status,
            "dataset_fingerprint": self.dataset_fingerprint,
            "dataset_version": self.dataset_version,
            "env_component_hashes": dict(self.env_component_hashes),
            "observation_dim": self.observation_dim,
            "observation_schema_version": self.observation_schema_version,
            "normalization_dir": str(self.normalization_dir) if self.normalization_dir else None,
            "normalization_manifest_hash": self.normalization_hash,
            "normalization_count": self.normalization_count,
            "n_envs": self.n_envs.as_dict(),
            "timesteps": self.timesteps.as_dict(),
            "source_commit": self.source_commit,
            "models": [archive.as_dict() for archive in self.models],
            "warnings": list(self.warnings),
        }


@dataclass
class CheckpointSelection:
    """The chosen checkpoint, why it was chosen, and what it is paired with."""

    seed: int
    archive: ModelArchive
    reason: str
    requested: str
    normalization_dir: Path
    normalization_hash: str
    normalizer_identity_ok: bool
    considered: List[Dict[str, object]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "seed": self.seed,
            "selected": self.archive.as_dict(),
            "reason": self.reason,
            "requested": self.requested,
            "normalization_dir": str(self.normalization_dir),
            "normalization_manifest_hash": self.normalization_hash,
            "normalizer_identity_ok": self.normalizer_identity_ok,
            "considered": list(self.considered),
            "notes": list(self.notes),
            "priority_order": list(CHECKPOINT_PRIORITY),
        }


# ---------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------


def _maybe_json(path: Path) -> Dict[str, object]:
    if not path.is_file():
        return {}
    try:
        return load_json(path)
    except SRPDIKError:
        return {}


def _int_or_none(value) -> Optional[int]:
    try:
        if value is None:
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _stage_horizon(stage_id: str) -> Optional[int]:
    match = re.match(r"^h(\d+)$", str(stage_id).strip())
    return int(match.group(1)) if match else None


def _read_csv_rows(path: Path, limit: Optional[int] = None) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    rows: List[Dict[str, str]] = []
    with open(path, newline="", encoding="utf-8") as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            if limit is not None and index >= limit:
                break
            rows.append(row)
    return rows


def _derive_n_envs(seed_dir: Path, resolved: Dict[str, object]) -> NEnvsReport:
    """Re-derive the effective ``n_envs`` from the training log's own rollout stride.

    ``training_metrics.csv`` carries one row per PPO update batch. The ``global_timestep`` stride
    between consecutive update rows is the rollout buffer size, which is ``n_steps * n_envs`` --
    so the buffer size divided by ``n_steps`` is what actually ran, regardless of what any config
    file claims.
    """
    report = NEnvsReport()
    ppo = resolved.get("ppo") if isinstance(resolved.get("ppo"), dict) else {}
    report.n_steps = _int_or_none(ppo.get("n_steps")) if isinstance(ppo, dict) else None
    batch_size = _int_or_none(ppo.get("batch_size")) if isinstance(ppo, dict) else None
    n_epochs = _int_or_none(ppo.get("n_epochs")) if isinstance(ppo, dict) else None

    rows = _read_csv_rows(seed_dir / "logs" / "training_metrics.csv")
    update_rows = [row for row in rows if (row.get("learning_rate") or "").strip() != ""]
    if not update_rows:
        report.effective_evidence = "training_metrics.csv absent or has no PPO update rows"
        return report

    report.num_rollouts = len(update_rows)
    report.n_updates = _int_or_none(update_rows[-1].get("n_updates"))
    steps = [_int_or_none(row.get("global_timestep")) for row in update_rows]
    steps = [value for value in steps if value is not None]
    strides = sorted({b - a for a, b in zip(steps, steps[1:])})
    positive = [stride for stride in strides if stride > 0]
    if not positive:
        report.effective_evidence = "could not derive a positive global_timestep stride"
        return report

    buffer_size = int(np.median(positive))
    report.rollout_buffer_size = buffer_size
    if report.n_steps and buffer_size % report.n_steps == 0:
        report.effective = buffer_size // report.n_steps
        report.effective_evidence = (
            f"rollout stride {buffer_size} in training_metrics.csv / n_steps {report.n_steps}"
            f" = {report.effective}"
            + ("" if len(positive) == 1 else f" (strides seen: {positive})")
        )
    else:
        report.effective_evidence = (
            f"rollout stride {buffer_size} is not an exact multiple of n_steps {report.n_steps}"
        )
    if report.num_rollouts and n_epochs and batch_size and buffer_size:
        minibatches = max(1, buffer_size // batch_size)
        report.minibatch_gradient_steps = report.num_rollouts * n_epochs * minibatches
    return report


def _derive_timesteps(seed_dir: Path, seed: SeedArtifact) -> TimestepReport:
    """Cross-check the declared timestep total and detect vector-env row aliasing."""
    report = TimestepReport()
    sources: Dict[str, Optional[int]] = {
        "run_state.total_timesteps_this_invocation": _int_or_none(
            seed.run_state.get("total_timesteps_this_invocation")
        ),
        "run_state.curriculum_summary.global_timestep": _int_or_none(
            (seed.run_state.get("curriculum_summary") or {}).get("global_timestep")
            if isinstance(seed.run_state.get("curriculum_summary"), dict)
            else None
        ),
        "curriculum_state.global_timestep": _int_or_none(
            seed.curriculum_state.get("global_timestep")
        ),
        "latest_checkpoint.global_timestep": _int_or_none(
            seed.latest_checkpoint.get("global_timestep")
        ),
        "training_result.total_timesteps": _int_or_none(
            seed.training_result.get("total_timesteps")
        ),
        "resolved_config.total_timesteps": _int_or_none(
            seed.resolved_config.get("total_timesteps")
        ),
    }

    step_metrics = seed_dir / "logs" / "step_metrics.csv"
    if step_metrics.is_file():
        timesteps: List[int] = []
        rows = 0
        with open(step_metrics, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                rows += 1
                value = _int_or_none(row.get("global_timestep"))
                if value is not None:
                    timesteps.append(value)
        report.step_metrics_rows = rows
        sources["step_metrics.csv rows"] = rows
        if timesteps:
            counts = collections.Counter(timesteps)
            report.unique_global_timesteps = len(counts)
            report.max_rows_per_global_timestep = max(counts.values())
            report.duplicate_global_timesteps = sum(
                count - 1 for count in counts.values() if count > 1
            )
            if report.max_rows_per_global_timestep > 1:
                report.episode_index_aliased = True
                report.alias_warning = (
                    f"{report.duplicate_global_timesteps} duplicated global_timestep row(s): "
                    f"{rows} rows over {report.unique_global_timesteps} distinct timesteps "
                    f"(up to {report.max_rows_per_global_timestep} rows per timestep). This is "
                    f"the signature of a vector env with n_envs > 1: episode_index is NOT unique "
                    f"across environments, so any episode-level statistic computed by grouping "
                    f"on episode_index alone is aliased across environments."
                )

    present = [value for value in sources.values() if value is not None]
    report.sources = sources
    report.sources_agree = len(set(present)) <= 1
    report.total_timesteps = (
        max(set(present), key=present.count) if present else None
    )
    return report


# ---------------------------------------------------------------------------------------
# loader
# ---------------------------------------------------------------------------------------


class TrainedArtifact:
    """A validated trained artifact: one or more seeds, their models and their normalizers."""

    def __init__(
        self,
        root: Path,
        *,
        integrity: ZipIntegrityReport,
        seeds: Dict[int, SeedArtifact],
        source: Path,
        temp_dir: Optional[Path] = None,
        aggregate_report: Optional[dict] = None,
        multiseed_summary: Optional[dict] = None,
    ) -> None:
        self.root = root
        self.integrity = integrity
        self.seeds = seeds
        self.source = source
        self._temp_dir = temp_dir
        self.aggregate_report = aggregate_report or {}
        self.multiseed_summary = multiseed_summary or {}

    # ---- lifecycle ------------------------------------------------------------------

    def close(self) -> None:
        """Remove the temporary extraction directory, if this artifact came from a ZIP."""
        if self._temp_dir is not None and Path(self._temp_dir).is_dir():
            shutil.rmtree(self._temp_dir, ignore_errors=True)
            self._temp_dir = None

    def __enter__(self) -> "TrainedArtifact":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    # ---- discovery ------------------------------------------------------------------

    @property
    def seed_ids(self) -> List[int]:
        return sorted(self.seeds)

    @property
    def is_multi_seed(self) -> bool:
        return len(self.seeds) > 1

    def seed(self, seed: Optional[int] = None) -> SeedArtifact:
        """One seed. ``None`` picks the only seed, or refuses when the artifact is multi-seed."""
        if seed is None:
            if len(self.seeds) != 1:
                raise ArtifactError(
                    f"artifact contains {len(self.seeds)} seeds {self.seed_ids}; an explicit "
                    f"seed is required"
                )
            return next(iter(self.seeds.values()))
        if int(seed) not in self.seeds:
            raise ArtifactError(
                f"seed {seed} not found in artifact; available seeds: {self.seed_ids}"
            )
        return self.seeds[int(seed)]

    def resolve_seeds(self, requested: Union[str, int, Sequence[int], None]) -> List[int]:
        """Expand a ``--seed`` value (``auto``/``all``/int/list) into concrete seed ids."""
        if requested is None or (isinstance(requested, str) and requested.strip().lower() in ("auto", "all", "")):
            return self.seed_ids
        if isinstance(requested, (int, np.integer)):
            values = [int(requested)]
        elif isinstance(requested, str):
            values = [int(part) for part in re.split(r"[,\s]+", requested.strip()) if part]
        else:
            values = [int(item) for item in requested]
        missing = [value for value in values if value not in self.seeds]
        if missing:
            raise ArtifactError(
                f"requested seed(s) {missing} not present in artifact; available: {self.seed_ids}"
            )
        return values

    def stages(self, seed: Optional[int] = None) -> Tuple[str, ...]:
        return self.seed(seed).completed_stages

    def total_timesteps(self, seed: Optional[int] = None) -> Optional[int]:
        return self.seed(seed).timesteps.total_timesteps

    # ---- checkpoint selection --------------------------------------------------------

    def select_checkpoint(
        self,
        *,
        seed: Optional[int] = None,
        requested: Union[str, Path, None] = "auto",
        stage: Optional[str] = None,
        allow_best_model: bool = True,
    ) -> CheckpointSelection:
        """Pick a checkpoint by the documented priority order.

        Priority:

        1. an explicit checkpoint path or archive name;
        2. the final checkpoint of the requested stage (or of the last completed stage);
        3. ``final_model``, when its manifest and file hash agree;
        4. ``best_model``, **only** when its normalizer identity matches the shipped statistics.

        Raises ``ArtifactError`` when the chosen checkpoint's normalizer does not match the
        normalization statistics shipped with the artifact -- see ``assert_normalizer_identity``.
        """
        entry = self.seed(seed)
        if entry.normalization_dir is None:
            raise ArtifactError(
                f"seed {entry.seed}: no normalization directory found; a policy cannot be "
                f"evaluated without the observation statistics it was trained with"
            )

        considered: List[Dict[str, object]] = []
        notes: List[str] = []
        requested_text = "auto" if requested is None else str(requested)

        candidate: Optional[ModelArchive] = None
        reason = ""

        # 1. explicit
        if requested is not None and str(requested).strip().lower() not in ("auto", ""):
            candidate = self._resolve_explicit(entry, requested)
            reason = SELECTION_EXPLICIT
            considered.append({"step": SELECTION_EXPLICIT, "resolved": candidate.name})
        else:
            # 2. final checkpoint of the requested (or last) stage
            candidate, note = self._stage_final_checkpoint(entry, stage)
            considered.append(
                {
                    "step": SELECTION_STAGE_FINAL,
                    "stage": stage or (entry.completed_stages[-1] if entry.completed_stages else None),
                    "resolved": candidate.name if candidate else None,
                    "note": note,
                }
            )
            if candidate is not None:
                reason = SELECTION_STAGE_FINAL
            else:
                notes.append(note)
                # 3. final_model
                final_model = entry.model_by_name("final_model")
                ok = final_model is not None and self._metadata_and_hash_ok(entry, final_model)
                considered.append(
                    {
                        "step": SELECTION_FINAL_MODEL,
                        "present": final_model is not None,
                        "metadata_and_hash_ok": ok,
                    }
                )
                if ok:
                    candidate = final_model
                    reason = SELECTION_FINAL_MODEL
                else:
                    # 4. best_model, only with a matching normalizer
                    best = entry.model_by_name("best_model")
                    identity_ok = bool(
                        best is not None
                        and best.normalization_manifest_hash
                        and best.normalization_manifest_hash == entry.normalization_hash
                    )
                    considered.append(
                        {
                            "step": SELECTION_BEST_MODEL,
                            "present": best is not None,
                            "allowed": allow_best_model,
                            "normalizer_identity_ok": identity_ok,
                        }
                    )
                    if best is not None and allow_best_model and identity_ok:
                        candidate = best
                        reason = SELECTION_BEST_MODEL
                    elif best is not None and not identity_ok:
                        notes.append(
                            "best_model was rejected: its normalization_manifest_hash "
                            f"{best.normalization_manifest_hash[:12]!r} does not match the "
                            f"shipped statistics {entry.normalization_hash[:12]!r}, so the "
                            "observation statistics it was written with are not in this artifact"
                        )

        if candidate is None:
            raise ArtifactError(
                f"seed {entry.seed}: no usable checkpoint found. Tried, in order: "
                f"{[item.get('step') for item in considered]}. "
                + (" ".join(notes) if notes else "")
            )

        identity_ok = self.assert_normalizer_identity(entry, candidate)
        return CheckpointSelection(
            seed=entry.seed,
            archive=candidate,
            reason=reason,
            requested=requested_text,
            normalization_dir=entry.normalization_dir,
            normalization_hash=entry.normalization_hash,
            normalizer_identity_ok=identity_ok,
            considered=considered,
            notes=notes,
        )

    def _resolve_explicit(self, entry: SeedArtifact, requested: Union[str, Path]) -> ModelArchive:
        text = str(requested)
        direct = entry.model_by_name(text) or entry.model_by_name(Path(text).stem)
        if direct is not None:
            return direct
        as_path = Path(text)
        for archive in entry.models:
            if archive.path == as_path or archive.path.name == as_path.name:
                return archive
        if as_path.is_file():
            return _describe_model_archive(as_path)
        available = sorted(archive.name for archive in entry.models)
        raise ArtifactError(
            f"seed {entry.seed}: explicit checkpoint {text!r} not found; available: {available}"
        )

    def _stage_final_checkpoint(
        self, entry: SeedArtifact, stage: Optional[str]
    ) -> Tuple[Optional[ModelArchive], str]:
        """The highest-timestep ``checkpoint_*`` archive belonging to a stage."""
        if not entry.completed_stages and stage is None:
            return None, "artifact records no completed curriculum stages"
        target = stage or entry.completed_stages[-1]
        tagged = [
            archive
            for archive in entry.models
            if archive.checkpoint_step is not None and archive.stage_id == target
        ]
        if tagged:
            best = max(tagged, key=lambda archive: archive.checkpoint_step or -1)
            return best, f"final checkpoint of stage {target!r}"
        if stage is not None:
            return None, (
                f"no checkpoint archive is tagged with curriculum_stage_id {stage!r}; "
                f"stages present in manifests: "
                f"{sorted({a.stage_id for a in entry.models if a.stage_id})}"
            )
        # No stage tagging at all: fall back to the highest-timestep checkpoint if it is also
        # the artifact's own recorded latest checkpoint, otherwise defer to final_model.
        steps = [archive for archive in entry.models if archive.checkpoint_step is not None]
        if not steps:
            return None, "artifact contains no checkpoint_<timestep> archive"
        best = max(steps, key=lambda archive: archive.checkpoint_step or -1)
        latest_name = Path(str(entry.latest_checkpoint.get("path", ""))).stem
        if latest_name and latest_name == best.name:
            return best, (
                f"highest-timestep checkpoint {best.name!r}, confirmed by "
                f"latest_checkpoint.json"
            )
        return None, (
            f"highest-timestep checkpoint {best.name!r} is not confirmed by "
            f"latest_checkpoint.json ({latest_name!r})"
        )

    def _metadata_and_hash_ok(self, entry: SeedArtifact, archive: ModelArchive) -> bool:
        if archive.manifest is None:
            return False
        if archive.manifest_sha256_matches is False:
            return False
        declared_total = entry.timesteps.total_timesteps
        if (
            declared_total is not None
            and archive.global_timestep is not None
            and int(archive.global_timestep) != int(declared_total)
        ):
            return False
        if archive.manifest.observation_dim not in (0, OBSERVATION_DIM):
            return False
        if archive.manifest.action_dim not in (0, ACTION_DIM):
            return False
        return True

    def assert_normalizer_identity(
        self, entry: SeedArtifact, archive: ModelArchive
    ) -> bool:
        """Refuse a checkpoint whose observation statistics are not the ones shipped.

        The training stack records, in each checkpoint manifest, the hash of the normalization
        manifest that was on disk when the checkpoint was written. An artifact exports only the
        *final* statistics, so an earlier checkpoint's statistics may simply not be present. A
        policy applied under the wrong whitening produces numbers that cannot be interpreted, so
        this is a hard refusal rather than a warning.
        """
        recorded = archive.normalization_manifest_hash
        shipped = entry.normalization_hash
        if not recorded:
            # No recorded hash: nothing to contradict, but say so out loud.
            entry.warnings.append(
                f"{archive.name}: manifest records no normalization_manifest_hash, so the "
                f"checkpoint/normalizer pairing could not be verified cryptographically"
            )
            return False
        if not shipped:
            raise ArtifactError(
                f"seed {entry.seed}: artifact ships no readable normalization manifest, so "
                f"{archive.name} cannot be paired with observation statistics"
            )
        if recorded != shipped:
            raise ArtifactError(
                f"MODEL_NORMALIZER_MISMATCH: seed {entry.seed} checkpoint {archive.name!r} was "
                f"written with normalization statistics {recorded[:12]}... but the artifact ships "
                f"{shipped[:12]}... (normalization_count="
                f"{entry.normalization_count}). Evaluating this checkpoint under statistics it "
                f"was not trained with would produce uninterpretable numbers. Refusing. "
                f"Select a checkpoint whose recorded hash matches the shipped statistics "
                f"(candidates: "
                f"{sorted(a.name for a in entry.models if a.normalization_manifest_hash == shipped)})."
            )
        return True

    # ---- reporting ------------------------------------------------------------------

    def manifest(self) -> dict:
        """The full artifact manifest, written verbatim to ``artifact_manifest.json``."""
        return {
            "schema_version": "evaluation-artifact-manifest-v1.0.0",
            "source": str(self.source),
            "extracted_root": str(self.root),
            "integrity": self.integrity.as_dict(),
            "is_multi_seed": self.is_multi_seed,
            "seed_ids": self.seed_ids,
            "seeds": {str(seed): entry.as_dict() for seed, entry in sorted(self.seeds.items())},
            "multiseed_summary_present": bool(self.multiseed_summary),
            "aggregate_report_present": bool(self.aggregate_report),
            "warnings": self.warnings(),
        }

    def warnings(self) -> List[str]:
        out: List[str] = []
        if not self.integrity.ok and self.integrity.is_zip:
            out.append("ZIP integrity screen reported problems; see integrity.unsafe_paths")
        for seed, entry in sorted(self.seeds.items()):
            for text in entry.warnings:
                out.append(f"seed {seed}: {text}")
            if entry.n_envs.mismatch:
                out.append(
                    f"seed {seed}: N_ENVS MISMATCH -- declared={entry.n_envs.declared}, "
                    f"resolved={entry.n_envs.resolved}, effective={entry.n_envs.effective} "
                    f"({entry.n_envs.effective_evidence}). The effective value is what ran."
                )
            if entry.timesteps.alias_warning:
                out.append(f"seed {seed}: {entry.timesteps.alias_warning}")
            if not entry.timesteps.sources_agree:
                out.append(
                    f"seed {seed}: timestep sources disagree: "
                    f"{ {k: v for k, v in entry.timesteps.sources.items() if v is not None} }"
                )
            if entry.source_commit in (None, ""):
                out.append(
                    f"seed {seed}: artifact records no source commit "
                    f"(source_state.git_available is false), so an exact code-level "
                    f"reproduction cannot be pinned from the artifact"
                )
        return out


def _describe_model_archive(path: Path) -> ModelArchive:
    manifest_path = path.with_suffix("").with_suffix("")
    manifest_path = path.parent / f"{path.stem}.manifest.json"
    archive = ModelArchive(
        name=path.stem,
        path=path,
        sha256=sha256_file(path),
        size_bytes=path.stat().st_size,
    )
    match = _CHECKPOINT_STEP_RE.match(path.stem)
    if match:
        archive.checkpoint_step = int(match.group(1))

    if manifest_path.is_file():
        archive.manifest_path = manifest_path
        payload = _maybe_json(manifest_path)
        if payload:
            try:
                manifest = CheckpointManifest.from_dict(payload)
            except (CheckpointError, TypeError, ValueError):
                manifest = None
            archive.manifest = manifest
            archive.global_timestep = _int_or_none(payload.get("global_timestep"))
            archive.stage_id = str(payload.get("curriculum_stage_id", "") or "")
            archive.stage_index = _int_or_none(payload.get("curriculum_stage_index"))
            archive.stage_local_timestep = _int_or_none(payload.get("stage_local_timestep"))
            archive.kind = str(payload.get("kind", "") or "")
            archive.normalization_manifest_hash = str(
                payload.get("normalization_manifest_hash", "") or ""
            )
            try:
                archive.normalization_count = float(payload.get("normalization_count"))
            except (TypeError, ValueError):
                archive.normalization_count = None
            claimed = str(payload.get("model_sha256", "") or "")
            if claimed:
                archive.manifest_sha256_matches = claimed == archive.sha256
    return archive


def _find_seed_dirs(root: Path) -> Dict[int, Path]:
    """Locate per-seed training directories anywhere under ``root``."""
    found: Dict[int, Path] = {}
    for candidate in sorted(root.rglob("*")):
        if not candidate.is_dir():
            continue
        if not any((candidate / marker).is_file() for marker in SEED_DIR_MARKERS):
            continue
        seed = None
        match = re.match(r"^seed_(\d+)$", candidate.name)
        if match:
            seed = int(match.group(1))
        else:
            run_state = _maybe_json(candidate / "run_state.json")
            seed = _int_or_none(run_state.get("seed"))
        if seed is None:
            continue
        # Prefer the shallowest path for a given seed (the canonical location).
        if seed not in found or len(candidate.parts) < len(found[seed].parts):
            found[seed] = candidate
    return found


def _load_seed(seed: int, seed_dir: Path) -> SeedArtifact:
    entry = SeedArtifact(seed=seed, root=seed_dir)
    entry.run_state = _maybe_json(seed_dir / "run_state.json")
    entry.resume_manifest = _maybe_json(seed_dir / "resume_manifest.json")
    entry.latest_checkpoint = _maybe_json(seed_dir / "latest_checkpoint.json")
    entry.curriculum_state = _maybe_json(seed_dir / "curriculum" / "curriculum_state.json")
    entry.resolved_config = _maybe_json(seed_dir / "configs" / "resolved_config.json")
    entry.seed_config = _maybe_json(seed_dir / "configs" / "seed_config.json")
    entry.run_manifest = _maybe_json(seed_dir / "metadata" / "run_manifest.json")
    entry.training_result = _maybe_json(seed_dir / "metadata" / "training_result.json")

    recorded_seed = _int_or_none(entry.run_state.get("seed"))
    if recorded_seed is not None and recorded_seed != seed:
        entry.warnings.append(
            f"directory implies seed {seed} but run_state.json records seed {recorded_seed}"
        )

    # curriculum
    stages = entry.curriculum_state.get("completed_stages")
    if not isinstance(stages, list):
        summary = entry.run_state.get("curriculum_summary")
        stages = summary.get("completed_stages") if isinstance(summary, dict) else []
    entry.completed_stages = tuple(str(item) for item in (stages or []))
    entry.curriculum_status = str(
        entry.curriculum_state.get("status")
        or (entry.run_state.get("curriculum_summary") or {}).get("status", "")
        if isinstance(entry.run_state.get("curriculum_summary"), dict)
        else entry.curriculum_state.get("status", "")
    )
    curriculum = entry.resolved_config.get("curriculum")
    if isinstance(curriculum, dict):
        for spec in curriculum.get("stages", []) or []:
            stage_id = str(spec.get("stage_id", ""))
            if not stage_id:
                continue
            budget = _int_or_none(spec.get("timestep_budget"))
            if budget is not None:
                entry.stage_budgets[stage_id] = budget
            horizon = _int_or_none(spec.get("horizon")) or _stage_horizon(stage_id)
            if horizon is not None:
                entry.stage_horizons[stage_id] = horizon
    for stage_id in entry.completed_stages:
        if stage_id not in entry.stage_horizons:
            horizon = _stage_horizon(stage_id)
            if horizon is not None:
                entry.stage_horizons[stage_id] = horizon

    entry.max_stage = _int_or_none(entry.run_state.get("max_stage"))
    try:
        entry.budget_scale = float(entry.run_state.get("budget_scale"))
    except (TypeError, ValueError):
        entry.budget_scale = None
    entry.device = str(entry.resolved_config.get("device", "") or "")
    resume_flag = entry.resolved_config.get("resume")
    entry.resume = bool(resume_flag) if resume_flag is not None else None
    entry.dataset_fingerprint = str(entry.run_state.get("dataset_fingerprint", "") or "")
    entry.dataset_version = str(entry.run_state.get("dataset_version", "") or "")
    hashes = entry.resolved_config.get("env_component_hashes")
    if not isinstance(hashes, dict) or not hashes:
        config_block = entry.run_manifest.get("config")
        hashes = (
            config_block.get("env_component_hashes")
            if isinstance(config_block, dict)
            else {}
        )
    entry.env_component_hashes = {str(k): str(v) for k, v in (hashes or {}).items()}
    entry.observation_dim = _int_or_none(entry.run_state.get("observation_dim"))
    entry.observation_schema_version = str(
        entry.run_state.get("observation_schema_version", "") or ""
    )
    source_state = _maybe_json(seed_dir / "metadata" / "source_state.json")
    entry.source_commit = source_state.get("commit") if source_state else None

    # normalization
    normalization_dir = seed_dir / "normalization"
    if (normalization_dir / STATS_FILENAME).is_file() and (
        normalization_dir / MANIFEST_FILENAME
    ).is_file():
        entry.normalization_dir = normalization_dir
        entry.normalization_hash = normalization_manifest_hash(normalization_dir)
        payload = _maybe_json(normalization_dir / MANIFEST_FILENAME)
        try:
            entry.normalization_count = float(payload.get("count"))
        except (TypeError, ValueError):
            entry.normalization_count = None
        declared_dim = _int_or_none(payload.get("observation_dim"))
        if declared_dim is not None and declared_dim != OBSERVATION_DIM:
            entry.warnings.append(
                f"normalization manifest declares observation_dim={declared_dim}, expected "
                f"{OBSERVATION_DIM}"
            )
        schema = str(payload.get("observation_schema_version", "") or "")
        if schema and schema != OBSERVATION_SCHEMA_VERSION:
            entry.warnings.append(
                f"normalization manifest declares observation_schema_version={schema!r}, "
                f"expected {OBSERVATION_SCHEMA_VERSION!r}"
            )
    else:
        entry.warnings.append(
            f"no complete normalization directory at {normalization_dir} "
            f"(need both {STATS_FILENAME} and {MANIFEST_FILENAME})"
        )

    # models
    models_dir = seed_dir / "models"
    if models_dir.is_dir():
        for path in sorted(models_dir.glob("*.zip")):
            entry.models.append(_describe_model_archive(path))
    if not entry.models:
        entry.warnings.append(f"no model archives found under {models_dir}")
    for archive in entry.models:
        if archive.manifest_sha256_matches is False:
            entry.warnings.append(
                f"{archive.name}: manifest model_sha256 does not match the archive's actual bytes"
            )

    # n_envs and timesteps
    entry.n_envs = _derive_n_envs(seed_dir, entry.resolved_config)
    run_block = entry.seed_config.get("run") if isinstance(entry.seed_config.get("run"), dict) else {}
    entry.n_envs.declared = _int_or_none(run_block.get("n_envs")) if run_block else None
    entry.n_envs.resolved = _int_or_none(entry.resolved_config.get("n_envs"))
    if entry.n_envs.effective is None:
        entry.n_envs.effective = entry.n_envs.resolved

    entry.timesteps = _derive_timesteps(seed_dir, entry)
    return entry


def load_trained_artifact(
    artifact: Union[str, Path],
    *,
    extract_root: Optional[Union[str, Path]] = None,
) -> TrainedArtifact:
    """Open a trained artifact ZIP or directory, validating it on the way in.

    A ZIP is hashed, CRC-checked and path-screened before extraction; unsafe member paths are a
    refusal, not a sanitised extraction. A directory is used in place with no copy.
    """
    source = Path(artifact)
    if not source.exists():
        raise ArtifactError(f"artifact not found: {source}")

    temp_dir: Optional[Path] = None
    if source.is_file():
        report = inspect_artifact_zip(source)
        if extract_root is not None:
            root = Path(extract_root) / source.stem
            root.mkdir(parents=True, exist_ok=True)
        else:
            temp_dir = Path(tempfile.mkdtemp(prefix="srpdik_artifact_"))
            root = temp_dir
        _safe_extract(source, root, report)
    elif source.is_dir():
        report = ZipIntegrityReport(is_zip=False, path=str(source))
        report.file_count = sum(1 for item in source.rglob("*") if item.is_file())
        report.member_count = report.file_count
        root = source
    else:
        raise ArtifactError(f"artifact is neither a file nor a directory: {source}")

    try:
        seed_dirs = _find_seed_dirs(root)
        if not seed_dirs:
            raise ArtifactError(
                f"no per-seed training output found under {root}. Expected a directory "
                f"containing one of {list(SEED_DIR_MARKERS)}."
            )
        seeds = {seed: _load_seed(seed, path) for seed, path in sorted(seed_dirs.items())}

        multiseed = {}
        for candidate in root.rglob("multiseed_summary.json"):
            multiseed = _maybe_json(candidate)
            break
        aggregate = {}
        for candidate in root.rglob("aggregate_report.json"):
            aggregate = _maybe_json(candidate)
            break

        return TrainedArtifact(
            root=root,
            integrity=report,
            seeds=seeds,
            source=source,
            temp_dir=temp_dir,
            aggregate_report=aggregate,
            multiseed_summary=multiseed,
        )
    except Exception:
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)
        raise


# ---------------------------------------------------------------------------------------
# model + normalizer loading
# ---------------------------------------------------------------------------------------


def load_policy_and_normalizer(
    selection: CheckpointSelection,
    *,
    device: str = "cpu",
    expected_dataset_fingerprint: Optional[str] = None,
):
    """Load the selected SB3 policy and its paired observation normalizer together.

    Validates the loaded policy's observation/action spaces against the locked dimensions before
    returning, so a shape mismatch surfaces here rather than at the first forward pass.
    """
    from srpdik.training.normalization import ObservationNormalizer
    from srpdik.training.ppo_factory import load_ppo

    model = load_ppo(selection.archive.path, env=None, device=device)

    obs_shape = tuple(getattr(model.observation_space, "shape", ()) or ())
    act_shape = tuple(getattr(model.action_space, "shape", ()) or ())
    if obs_shape != (OBSERVATION_DIM,):
        raise ArtifactError(
            f"{selection.archive.name}: observation space {obs_shape} does not match the locked "
            f"dimension ({OBSERVATION_DIM},)"
        )
    if act_shape != (ACTION_DIM,):
        raise ArtifactError(
            f"{selection.archive.name}: action space {act_shape} does not match the locked "
            f"dimension ({ACTION_DIM},)"
        )

    normalizer = ObservationNormalizer.load(
        selection.normalization_dir,
        expected_dataset_fingerprint=expected_dataset_fingerprint,
        training=False,
    )
    return model, normalizer


def describe_policy_parameters(model) -> dict:
    """Parameter counts, finiteness and the learned log-std of a loaded policy."""
    import torch

    policy = model.policy
    total = int(sum(parameter.numel() for parameter in policy.parameters()))
    trainable = int(
        sum(parameter.numel() for parameter in policy.parameters() if parameter.requires_grad)
    )
    finite = all(
        bool(torch.isfinite(tensor).all())
        for tensor in policy.state_dict().values()
        if tensor.is_floating_point()
    )
    log_std = getattr(policy, "log_std", None)
    log_std_values = (
        [float(value) for value in log_std.detach().cpu().numpy().reshape(-1)]
        if log_std is not None
        else []
    )
    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "all_parameters_finite": finite,
        "num_timesteps": int(getattr(model, "num_timesteps", 0)),
        "n_updates": int(getattr(model, "_n_updates", 0)),
        "seed": getattr(model, "seed", None),
        "device": str(getattr(model, "device", "")),
        "learned_log_std": log_std_values,
        "learned_sigma": [float(np.exp(value)) for value in log_std_values],
        "observation_space": list(getattr(model.observation_space, "shape", ()) or ()),
        "action_space": list(getattr(model.action_space, "shape", ()) or ()),
    }
