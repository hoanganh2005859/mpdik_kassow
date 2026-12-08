"""Build the official MPDIK-PPO-DLS package ZIP.

    python scripts/build_mpdik_package.py

Collects exactly the files listed in ``_INCLUDE_GLOBS`` (below ``_EXCLUDE_DIR_NAMES``/
``_EXCLUDE_SUFFIXES``), writes ``SOURCE_PACKAGE_MANIFEST.json`` and ``SHA256SUMS.txt`` at the
project root (also included in the ZIP), then zips everything under one root folder
``KR810_MPDIK_PPO_DLS_OFFICIAL_PROGRAMS_V1/`` at
``dist/KR810_MPDIK_PPO_DLS_OFFICIAL_PROGRAMS_V1.zip``. Never includes dataset NPZ/ZIP files,
``.venv``, ``__pycache__``, ``.pytest_cache``, checkpoints, training run output, backups, or
secrets -- see ``_EXCLUDE_DIR_NAMES``.
"""

import datetime
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ROOT_FOLDER_NAME = "KR810_MPDIK_PPO_DLS_OFFICIAL_PROGRAMS_V1"
ZIP_NAME = f"{ROOT_FOLDER_NAME}.zip"
DIST_DIR = PROJECT_ROOT / "dist"

_EXCLUDE_DIR_NAMES = {
    ".venv", "__pycache__", ".pytest_cache", ".git", "backups", "runs", "results",
    "dist", "evaluate_train", "kaggle", "docs", "node_modules",
}
_EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".npz"}
_EXCLUDE_EXACT_RELATIVE = {
    # Unrelated in-flight work explicitly out of scope for this package (see
    # reports/SOURCE_AUDIT_BEFORE_MPDIK.md section 6).
    "configs/evaluation",
    # Depends on kaggle/create_kaggle_package.py etc, deliberately excluded (Kaggle deployment
    # tooling, not srpdik/MPDIK functionality) -- would fail to import from the extracted package.
    "tests/test_kaggle_pipeline.py",
}

_INCLUDE_TOP_LEVEL_DIRS = ("srpdik", "configs", "assets", "tests", "scripts", "reports")
_INCLUDE_TOP_LEVEL_FILES = (
    "pyproject.toml",
    "requirements.txt",
    "README.md",
    "README_MPDIK_KR810.md",
    "verify_source_package.py",
)


def _is_excluded(relative_path: Path) -> bool:
    parts = relative_path.parts
    if any(part in _EXCLUDE_DIR_NAMES for part in parts):
        return True
    if relative_path.suffix in _EXCLUDE_SUFFIXES:
        return True
    posix = relative_path.as_posix()
    for excluded in _EXCLUDE_EXACT_RELATIVE:
        if posix == excluded or posix.startswith(excluded + "/"):
            return True
    return False


def collect_files() -> list:
    files = []
    for dirname in _INCLUDE_TOP_LEVEL_DIRS:
        root = PROJECT_ROOT / dirname
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if path.is_dir():
                continue
            rel = path.relative_to(PROJECT_ROOT)
            if _is_excluded(rel):
                continue
            files.append(rel)
    for name in _INCLUDE_TOP_LEVEL_FILES:
        path = PROJECT_ROOT / name
        if path.is_file():
            files.append(Path(name))
    return sorted(set(files))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(PROJECT_ROOT),
            capture_output=True, text=True, check=True,
        )
        return result.stdout.strip()
    except Exception:  # noqa: BLE001 - manifest field is best-effort
        return ""


def build_manifest(files: list) -> dict:
    entries = []
    for rel in files:
        path = PROJECT_ROOT / rel
        entries.append(
            {
                "path": rel.as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )
    return {
        "package_name": ROOT_FOLDER_NAME,
        "method": "MPDIK-PPO-DLS",
        "method_version": "0.1.0-mpdik",
        "observation_schema_version": "mpdik-18d-v1.0.0",
        "action_semantics": "absolute_joint_target",
        "reward_schema_version": "mpdik-paper-reward-v1.0.0",
        "git_commit": _git_commit(),
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "file_count": len(entries),
        "files": entries,
    }


def write_manifest_and_shasums(manifest: dict) -> None:
    manifest_path = PROJECT_ROOT / "SOURCE_PACKAGE_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    shasums_path = PROJECT_ROOT / "SHA256SUMS.txt"
    lines = [f"{entry['sha256']}  {entry['path']}" for entry in manifest["files"]]
    shasums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_zip(files: list) -> Path:
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DIST_DIR / ZIP_NAME
    if zip_path.exists():
        zip_path.unlink()

    manifest_files = [Path("SOURCE_PACKAGE_MANIFEST.json"), Path("SHA256SUMS.txt")]
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in files + manifest_files:
            src = PROJECT_ROOT / rel
            arcname = f"{ROOT_FOLDER_NAME}/{rel.as_posix()}"
            zf.write(src, arcname)
    return zip_path


def main() -> int:
    files = collect_files()
    manifest = build_manifest(files)
    write_manifest_and_shasums(manifest)
    zip_path = build_zip(files)

    zip_sha256 = _sha256(zip_path)
    sha_path = zip_path.with_suffix(zip_path.suffix + ".sha256")
    sha_path.write_text(f"{zip_sha256}  {zip_path.name}\n", encoding="utf-8")

    print(f"files packaged: {len(files)}")
    print(f"zip:            {zip_path}")
    print(f"zip sha256:     {zip_sha256}")
    print(f"sha256 file:    {sha_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
