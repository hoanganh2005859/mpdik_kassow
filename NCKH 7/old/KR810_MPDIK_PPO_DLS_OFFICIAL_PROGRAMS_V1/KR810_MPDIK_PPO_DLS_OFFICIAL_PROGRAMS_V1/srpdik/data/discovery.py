"""Dataset v2 root discovery.

The dataset root is *always* an explicit CLI/config value in production code. Discovery exists
only as a convenience for local runs and tests, and its result is never written back into
source: callers pass what it finds down as an ordinary argument.

A candidate must pass structural validation to be considered at all. Among valid candidates,
the ranking prefers a validated public release over a working directory, because working
directories carry protected joint references that this project must never read.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

from srpdik.constants import DATASET_VERSION
from srpdik.exceptions import DatasetError
from srpdik.utils.json_io import load_json

#: Files/directories every valid Dataset v2 root must expose.
REQUIRED_ENTRIES = (
    "VERSION",
    "DATASET_MANIFEST.json",
    "trials/development.npz",
    "trajectories/development",
    "trajectories/public_trajectory_manifest.csv",
)

#: A root exposing any of these is a working/protected export, not a public release.
PROTECTED_MARKER_ENTRIES = (
    "trials/protected",
    "trajectories/protected",
    "protected",
)

_NAME_HINTS_POSITIVE = ("dataset_v2", "tier0_tier4_dataset", "public", "release")
_NAME_HINTS_NEGATIVE = ("work", "protected", "frozen", "devval")


@dataclass(frozen=True)
class DatasetCandidate:
    """A directory that passed structural validation, with its ranking score and reasons."""

    root: Path
    version: str
    protected_content_included: Optional[bool]
    score: int
    notes: tuple


def _missing_entries(root: Path) -> List[str]:
    return [entry for entry in REQUIRED_ENTRIES if not (root / entry).exists()]


def _protected_markers(root: Path) -> List[str]:
    return [entry for entry in PROTECTED_MARKER_ENTRIES if (root / entry).exists()]


def validate_dataset_root(root: Path, *, strict: bool = True) -> DatasetCandidate:
    """Structurally validate a Dataset v2 root and score it as a discovery candidate.

    Checks the VERSION file, the manifest, and the presence of every required entry. With
    ``strict=True`` (the default), a root carrying protected-export markers is rejected outright
    rather than merely down-ranked.

    Raises:
        DatasetError: if the root is not a directory, is missing required entries, declares an
            unexpected dataset version, or (strict) exposes protected content.
    """
    root = Path(root)
    if not root.is_dir():
        raise DatasetError(f"dataset root is not a directory: {root}")

    missing = _missing_entries(root)
    if missing:
        raise DatasetError(f"dataset root {root} is missing required entries: {missing}")

    version = (root / "VERSION").read_text(encoding="utf-8").strip()
    if version != DATASET_VERSION:
        raise DatasetError(
            f"dataset root {root} declares VERSION {version!r}, expected {DATASET_VERSION!r}"
        )

    manifest = load_json(root / "DATASET_MANIFEST.json")
    manifest_version = str(manifest.get("version", "")).strip()
    if manifest_version != DATASET_VERSION:
        raise DatasetError(
            f"DATASET_MANIFEST.json in {root} declares version {manifest_version!r}, expected "
            f"{DATASET_VERSION!r}"
        )

    protected_flag = manifest.get("protected_content_included")
    markers = _protected_markers(root)
    if strict and (markers or protected_flag is True):
        raise DatasetError(
            f"dataset root {root} exposes protected content "
            f"(markers={markers}, protected_content_included={protected_flag}); this project "
            "must only read a public export"
        )

    notes = []
    score = 100
    if protected_flag is False:
        score += 40
        notes.append("manifest declares protected_content_included=false")
    elif protected_flag is None:
        score -= 20
        notes.append("manifest does not declare protected_content_included")
    if markers:
        score -= 100
        notes.append(f"protected markers present: {markers}")

    lowered = root.name.lower()
    for hint in _NAME_HINTS_POSITIVE:
        if hint in lowered:
            score += 10
            notes.append(f"name hint '+{hint}'")
    for hint in _NAME_HINTS_NEGATIVE:
        if hint in lowered:
            score -= 25
            notes.append(f"name hint '-{hint}'")

    return DatasetCandidate(
        root=root.resolve(),
        version=version,
        protected_content_included=protected_flag,
        score=score,
        notes=tuple(notes),
    )


def find_dataset_candidates(search_roots: Sequence[Path]) -> List[DatasetCandidate]:
    """Return every valid Dataset v2 root among the immediate children of ``search_roots``.

    Directories that fail validation are silently skipped -- discovery reports what it found,
    it does not diagnose everything it rejected.
    """
    candidates: List[DatasetCandidate] = []
    seen = set()
    for search_root in search_roots:
        search_root = Path(search_root)
        if not search_root.is_dir():
            continue
        for child in sorted(search_root.iterdir()):
            if not child.is_dir():
                continue
            resolved = child.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            try:
                candidates.append(validate_dataset_root(child, strict=True))
            except DatasetError:
                continue
    candidates.sort(key=lambda c: (-c.score, str(c.root)))
    return candidates


def discover_dataset_root(
    search_roots: Optional[Sequence[Path]] = None,
    *,
    required: bool = True,
) -> Optional[Path]:
    """Best-ranked valid Dataset v2 root among the children of ``search_roots``.

    Args:
        search_roots: Directories whose immediate children are examined. Defaults to the parent
            of the project root (its sibling directories).
        required: When True, raise DatasetError if nothing valid is found; when False, return
            None so a caller (e.g. a test fixture) can skip.
    """
    from srpdik.paths import project_root

    roots = list(search_roots) if search_roots is not None else [project_root().parent]
    candidates = find_dataset_candidates(roots)
    if not candidates:
        if required:
            raise DatasetError(
                f"no valid Dataset v2 root found under {[str(r) for r in roots]}; pass "
                "--dataset-root explicitly"
            )
        return None
    return candidates[0].root
