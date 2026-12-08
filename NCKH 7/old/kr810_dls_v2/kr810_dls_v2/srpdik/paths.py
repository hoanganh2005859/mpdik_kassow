"""Project-relative path resolution.

Every path is derived from this file's own location via ``pathlib.Path`` -- never a hardcoded
drive-letter or POSIX absolute literal -- so it resolves correctly regardless of the caller's
current working directory. This module never scans the filesystem for a Dataset v2 root; that
is always an explicit, caller-supplied path (see ``srpdik.data.discovery``).
"""

from pathlib import Path

#: srpdik/paths.py -> srpdik/ -> project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PACKAGE_DIR = Path(__file__).resolve().parent


def project_root() -> Path:
    """Absolute path to the project root, derived from this file's location."""
    return PROJECT_ROOT


def package_dir() -> Path:
    """Absolute path to the ``srpdik/`` package directory itself."""
    return PACKAGE_DIR


def resolve_project_path(relative_path: str) -> Path:
    """Resolve a project-relative path (e.g. ``'configs/base.json'``) against the project root."""
    return PROJECT_ROOT / relative_path


def config_dir() -> Path:
    """``configs/`` under the project root."""
    return PROJECT_ROOT / "configs"


def config_path(filename: str) -> Path:
    """Resolve a single config filename under ``configs/``."""
    return config_dir() / filename


def assets_dir() -> Path:
    """``assets/`` under the project root (ported KR810 MJCF + meshes)."""
    return PROJECT_ROOT / "assets"


def default_model_path() -> Path:
    """The ported KR810 MJCF model path."""
    return assets_dir() / "kr810.xml"


def tests_dir() -> Path:
    return PROJECT_ROOT / "tests"


def docs_dir() -> Path:
    return PROJECT_ROOT / "docs"
