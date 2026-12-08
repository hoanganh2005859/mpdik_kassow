"""The project must stand on its own: no runtime dependency on the reference repo."""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

from srpdik.paths import package_dir, project_root

FORBIDDEN_ROOTS = {"mpdik_kassow", "kinematics", "algorithms", "evaluation", "evaluation_v2", "utils"}
#: ``srpdik.utils`` is ours; only a bare top-level ``utils`` would be the reference repo's.
ALLOWED_PREFIXES = ("srpdik",)


def _imported_roots(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                roots.add(node.module.split(".")[0])
    return roots


def test_no_source_file_imports_the_reference_repo():
    offenders = {}
    for path in sorted(package_dir().rglob("*.py")):
        roots = _imported_roots(path)
        bad = {
            root
            for root in roots
            if root in FORBIDDEN_ROOTS and not root.startswith(ALLOWED_PREFIXES)
        }
        if bad:
            offenders[str(path.relative_to(project_root()))] = sorted(bad)
    assert not offenders, f"forbidden imports from the reference repo: {offenders}"


def test_package_imports_from_a_clean_interpreter():
    """Import the whole package in a fresh process and assert nothing pulled in the source repo."""
    script = (
        "import sys;"
        "import srpdik, srpdik.config, srpdik.envs.srppo_dls_env, srpdik.cli.preflight;"
        "leaked=[m for m in sys.modules if m.split('.')[0]=='mpdik_kassow'];"
        "print('LEAKED' if leaked else 'CLEAN')"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(project_root()),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert completed.returncode == 0, completed.stderr
    assert "CLEAN" in completed.stdout


def test_no_hardcoded_absolute_paths_in_source():
    """Paths are derived from ``__file__`` or supplied by the caller -- never baked in."""
    offenders = []
    for path in sorted(package_dir().rglob("*.py")):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            # A drive-letter literal or a POSIX root path inside a string literal.
            for marker in ('"D:', "'D:", '"C:', "'C:", '"/home/', '"/Users/', '"/data/'):
                if marker in line:
                    offenders.append(f"{path.name}:{lineno}: {stripped}")
    assert not offenders, f"hardcoded absolute paths: {offenders}"


@pytest.mark.parametrize("filename", ["base.json", "smoke_env.json", "safety.json", "reward.json"])
def test_configs_do_not_embed_a_dataset_root(filename):
    text = (project_root() / "configs" / filename).read_text(encoding="utf-8")
    assert "D:\\" not in text and "D:/" not in text
    assert "dataset_root" not in text.replace("dataset_root_policy", "")
