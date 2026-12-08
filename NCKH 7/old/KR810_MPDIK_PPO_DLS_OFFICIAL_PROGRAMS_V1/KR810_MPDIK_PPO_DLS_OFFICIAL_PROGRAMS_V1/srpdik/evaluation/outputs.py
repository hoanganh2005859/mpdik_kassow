"""Output data files for one evaluation run.

Every run writes the same fixed set of files under ``evaluation_outputs/<run_id>/``, so a
downstream reader never has to branch on which artifact produced them. The schema is declared in
:data:`OUTPUT_FILES` and asserted by ``verify_output_schema`` after a run, which is what lets the
notebook say "the export is complete" rather than hoping.

Formatting rules, applied uniformly:

- CSV is written with ``\\n`` line endings and a stable, explicitly-ordered header. Booleans are
  ``true``/``false``, non-finite floats are the empty string -- so a NaN never silently becomes the
  string ``"nan"`` in a downstream parse.
- Parquet is written when ``pyarrow`` is importable and skipped with a recorded note otherwise;
  the CSV is always authoritative, so a missing optional dependency degrades the export rather than
  failing the run.
- JSON is sorted and indented via ``srpdik.utils.json_io.dump_json``, and every float in it is
  finite (non-finite values are replaced by ``null``) so the files stay strict-JSON parseable.
"""

import csv
import math
import platform
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from srpdik.evaluation.engine import WAYPOINT_COLUMNS
from srpdik.utils.checksum import sha256_file
from srpdik.utils.json_io import dump_json

#: Every file a completed run must produce. ``required`` files are asserted by
#: ``verify_output_schema``; ``optional`` ones record why they are absent instead.
OUTPUT_FILES: Tuple[Tuple[str, bool], ...] = (
    ("artifact_manifest.json", True),
    ("checkpoint_manifest.json", True),
    ("normalization_manifest.json", True),
    ("evaluation_config.json", True),
    ("environment_manifest.json", True),
    ("performance_profile.json", True),
    ("waypoint_results.csv", True),
    ("waypoint_results.parquet", False),
    ("trajectory_results.csv", True),
    ("method_summary.csv", True),
    ("grouped_summary.csv", True),
    ("waypoint_depth_summary.csv", True),
    ("paired_comparison.csv", True),
    ("rescue_degradation.csv", True),
    ("failure_streaks.csv", True),
    ("continuity_metrics.csv", True),
    ("safety_metrics.csv", True),
    ("convergence_reason_counts.csv", True),
    ("bootstrap_confidence_intervals.json", True),
    ("gate_results.json", True),
    ("EVALUATION_REPORT.md", True),
)

REQUIRED_OUTPUT_FILES = tuple(name for name, required in OUTPUT_FILES if required)
OPTIONAL_OUTPUT_FILES = tuple(name for name, required in OUTPUT_FILES if not required)


def _format_cell(value) -> str:
    """One CSV cell. NaN/Inf become empty, booleans become lowercase literals."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (np.bool_,)):
        return "true" if bool(value) else "false"
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return "" if not math.isfinite(number) else repr(number)
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return str(value)


def write_csv(
    path: Union[str, Path], rows: Sequence[dict], columns: Optional[Sequence[str]] = None
) -> Path:
    """Write ``rows`` as CSV with a stable header, creating parent directories."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if columns is None:
        if rows:
            seen: List[str] = []
            for row in rows:
                for key in row:
                    if key not in seen:
                        seen.append(key)
            columns = seen
        else:
            columns = []
    with open(target, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(list(columns))
        for row in rows:
            writer.writerow([_format_cell(row.get(column)) for column in columns])
    return target


def write_parquet(
    path: Union[str, Path], rows: Sequence[dict], columns: Optional[Sequence[str]] = None
) -> Tuple[Optional[Path], str]:
    """Write Parquet when ``pyarrow`` is available. Returns ``(path_or_None, note)``."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        return None, "pyarrow is not installed; the CSV export is authoritative"

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if columns is None:
        columns = list(WAYPOINT_COLUMNS) if rows else []
    table_data: Dict[str, list] = {}
    for column in columns:
        values = [row.get(column) for row in rows]
        cleaned = []
        for value in values:
            if isinstance(value, (np.bool_,)):
                cleaned.append(bool(value))
            elif isinstance(value, (np.integer,)):
                cleaned.append(int(value))
            elif isinstance(value, (np.floating,)):
                cleaned.append(float(value))
            else:
                cleaned.append(value)
        table_data[column] = cleaned
    try:
        table = pa.table(table_data)
        pq.write_table(table, target)
    except Exception as exc:  # pragma: no cover - depends on optional dependency behaviour
        return None, f"pyarrow failed to write Parquet: {type(exc).__name__}: {exc}"
    return target, "written"


def _sanitize_json(payload):
    """Replace non-finite floats with ``None`` so the JSON stays strictly parseable."""
    if isinstance(payload, dict):
        return {key: _sanitize_json(value) for key, value in payload.items()}
    if isinstance(payload, (list, tuple)):
        return [_sanitize_json(item) for item in payload]
    if isinstance(payload, (np.bool_,)):
        return bool(payload)
    if isinstance(payload, (np.integer,)):
        return int(payload)
    if isinstance(payload, (float, np.floating)):
        number = float(payload)
        return number if math.isfinite(number) else None
    if isinstance(payload, np.ndarray):
        return _sanitize_json(payload.tolist())
    if isinstance(payload, Path):
        return str(payload)
    return payload


def write_json(path: Union[str, Path], payload: dict) -> Path:
    """Write sanitized, sorted JSON."""
    target = Path(path)
    dump_json(target, _sanitize_json(payload))
    return target


def environment_manifest(
    *,
    device: str,
    dls_workers: int,
    policy_batch_size: int,
    extra: Optional[dict] = None,
) -> dict:
    """Machine, interpreter and package identity for the run."""
    packages: Dict[str, str] = {}
    for name in ("numpy", "mujoco", "gymnasium", "torch", "stable_baselines3", "pyarrow"):
        try:
            module = __import__(name)
            packages[name] = str(getattr(module, "__version__", "unknown"))
        except ImportError:
            packages[name] = "not installed"

    torch_info: Dict[str, object] = {}
    try:
        import torch

        torch_info = {
            "version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
            "cuda_device_name": (
                torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
            ),
            "num_threads": int(torch.get_num_threads()),
        }
    except ImportError:
        torch_info = {"version": "not installed"}

    try:
        cpu_count = len(__import__("os").sched_getaffinity(0))  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        cpu_count = __import__("os").cpu_count() or 0

    payload = {
        "schema_version": "evaluation-environment-v1.0.0",
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": cpu_count,
        "packages": packages,
        "torch": torch_info,
        "execution": {
            "device": device,
            "dls_workers": dls_workers,
            "policy_batch_size": policy_batch_size,
            "gpu_used_for": "batched policy actor inference across independent trials only",
            "cpu_used_for": "DLS solve, FK, Jacobian, MuJoCo, safety probe, observation build",
            "sequential_waypoints_never_batched": True,
        },
    }
    if extra:
        payload.update(extra)
    return payload


@dataclass
class WrittenOutputs:
    """What a run actually produced, for the session summary and the export step."""

    run_dir: Path
    written: Dict[str, Path]
    skipped: Dict[str, str]

    @property
    def missing_required(self) -> List[str]:
        return [name for name in REQUIRED_OUTPUT_FILES if name not in self.written]

    @property
    def complete(self) -> bool:
        return not self.missing_required

    def as_dict(self) -> dict:
        return {
            "run_dir": str(self.run_dir),
            "written": {name: str(path) for name, path in sorted(self.written.items())},
            "skipped": dict(sorted(self.skipped.items())),
            "missing_required": self.missing_required,
            "complete": self.complete,
        }


def verify_output_schema(run_dir: Union[str, Path]) -> dict:
    """Check a finished run directory against :data:`OUTPUT_FILES`.

    Also confirms every CSV parses, has a header, and has uniform row width -- an empty table is
    legitimate (a method may produce no rows for a facet), a ragged one is not.
    """
    root = Path(run_dir)
    present: Dict[str, dict] = {}
    missing_required: List[str] = []
    missing_optional: List[str] = []
    problems: List[str] = []

    for name, required in OUTPUT_FILES:
        path = root / name
        if not path.is_file():
            (missing_required if required else missing_optional).append(name)
            continue
        entry: Dict[str, object] = {
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        if name.endswith(".csv"):
            with open(path, newline="", encoding="utf-8") as handle:
                reader = csv.reader(handle)
                try:
                    header = next(reader)
                except StopIteration:
                    problems.append(f"{name}: file is empty (no header row)")
                    present[name] = entry
                    continue
                widths = set()
                rows = 0
                for row in reader:
                    rows += 1
                    widths.add(len(row))
            entry.update({"columns": len(header), "rows": rows, "header": header})
            if widths and widths != {len(header)}:
                problems.append(
                    f"{name}: ragged rows -- header has {len(header)} columns, rows have "
                    f"{sorted(widths)}"
                )
        elif name.endswith(".json"):
            import json

            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                entry["top_level_keys"] = sorted(payload) if isinstance(payload, dict) else None
            except json.JSONDecodeError as exc:
                problems.append(f"{name}: invalid JSON ({exc})")
        present[name] = entry

    return {
        "run_dir": str(root),
        "present": present,
        "missing_required": missing_required,
        "missing_optional": missing_optional,
        "problems": problems,
        "ok": not missing_required and not problems,
    }


def export_artifacts_zip(
    run_dirs: Sequence[Union[str, Path]],
    zip_path: Union[str, Path],
    *,
    extra_files: Optional[Sequence[Union[str, Path]]] = None,
    arc_root: str = "evaluation_outputs",
) -> dict:
    """Bundle one or more run directories into the Kaggle export ZIP."""
    target = Path(zip_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    members: List[str] = []
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for run_dir in run_dirs:
            root = Path(run_dir)
            if not root.is_dir():
                continue
            for path in sorted(root.rglob("*")):
                if not path.is_file():
                    continue
                arcname = f"{arc_root}/{root.name}/{path.relative_to(root).as_posix()}"
                archive.write(path, arcname)
                members.append(arcname)
        for extra in extra_files or ():
            path = Path(extra)
            if path.is_file():
                arcname = f"{arc_root}/{path.name}"
                archive.write(path, arcname)
                members.append(arcname)
    return {
        "zip_path": str(target),
        "sha256": sha256_file(target),
        "size_bytes": target.stat().st_size,
        "member_count": len(members),
        "members": members,
    }
