"""Fail-closed dataset-split access guard.

Policy (design section 17.1):

- ``development``: allowed. The only split any training-related loader may read.
- ``validation``: allowed only with explicit authorization, for a single confirmation run of an
  already-locked config -- never for tuning, and never in training mode.
- ``frozen_test``: always denied here. A frozen run needs its own dedicated, ledger-gated path.

This module never opens the *contents* of a split; it reasons only about split names and path
strings. Unknown names, ambiguous aliases, and paths containing a frozen marker are all
rejected -- unknown means denied.
"""

from pathlib import Path
from typing import Optional, Union

from srpdik.constants import (
    KNOWN_SPLITS,
    SPLIT_DEVELOPMENT,
    SPLIT_FROZEN_TEST,
    SPLIT_VALIDATION,
)
from srpdik.exceptions import SplitAccessDenied

#: Alias -> canonical split name. Only exact, unambiguous aliases are accepted; anything not
#: listed (including partial matches like bare "test" or "frozen") is rejected as unknown
#: rather than guessed at.
_SPLIT_ALIASES = {
    "development": SPLIT_DEVELOPMENT,
    "dev": SPLIT_DEVELOPMENT,
    "validation": SPLIT_VALIDATION,
    "val": SPLIT_VALIDATION,
    "frozen_test": SPLIT_FROZEN_TEST,
}

#: Substrings marking a path as touching frozen data, independent of the declared split name
#: (defence in depth against a mislabeled caller).
_FROZEN_PATH_MARKERS = ("frozen_test", "frozen-test", "eval_frozen", "frozen_public")


def canonicalize_split(split_name: str) -> str:
    """Resolve a split alias to its canonical name, or raise SplitAccessDenied."""
    if not isinstance(split_name, str) or not split_name.strip():
        raise SplitAccessDenied("split name must be a non-empty string")
    key = split_name.strip().lower()
    if key not in _SPLIT_ALIASES:
        raise SplitAccessDenied(
            f"unknown or ambiguous split name {split_name!r}; known aliases: "
            f"{sorted(_SPLIT_ALIASES)}"
        )
    canonical = _SPLIT_ALIASES[key]
    if canonical not in KNOWN_SPLITS:
        raise SplitAccessDenied(
            f"split {split_name!r} resolved to an unrecognized canonical split {canonical!r}"
        )
    return canonical


def _assert_path_not_frozen(path: Optional[Union[str, Path]]) -> None:
    if path is None:
        return
    text = str(path).lower()
    for marker in _FROZEN_PATH_MARKERS:
        if marker in text:
            raise SplitAccessDenied(
                f"path {path!r} contains a frozen marker ({marker!r}); denied regardless of the "
                "declared split name"
            )


def assert_split_access_allowed(
    split_name: str,
    *,
    path: Optional[Union[str, Path]] = None,
    training_mode: bool = True,
    validation_authorized: bool = False,
) -> str:
    """Fail-closed split access check. Returns the canonical split name on success.

    Args:
        split_name: Requested split (alias-tolerant, but only for exact known aliases).
        path: Optional path to screen for frozen markers.
        training_mode: True for any training-related loader. In training mode only
            ``development`` is permitted -- validation is denied even if authorized, because a
            confirmation run is by definition not training.
        validation_authorized: Explicit opt-in required to read ``validation`` outside training
            mode.

    Raises:
        SplitAccessDenied: on an unknown split, a frozen-marked path, any frozen_test request, a
            non-development split in training mode, or unauthorized validation access.
    """
    canonical = canonicalize_split(split_name)
    _assert_path_not_frozen(path)

    if canonical == SPLIT_FROZEN_TEST:
        raise SplitAccessDenied(
            "frozen_test access is always denied by this guard; a frozen evaluation requires its "
            "own dedicated, ledger-gated path (not implemented in this phase)."
        )
    if training_mode and canonical != SPLIT_DEVELOPMENT:
        raise SplitAccessDenied(
            f"training mode may only read the development split; {canonical!r} was requested. "
            "Pass training_mode=False for an explicitly authorized confirmation run."
        )
    if canonical == SPLIT_VALIDATION and not validation_authorized:
        raise SplitAccessDenied(
            "validation access requires explicit authorization (validation_authorized=True); "
            "refusing by default (fail-closed)."
        )
    return canonical


def is_split_access_allowed(
    split_name: str,
    *,
    path: Optional[Union[str, Path]] = None,
    training_mode: bool = True,
    validation_authorized: bool = False,
) -> bool:
    """Non-raising convenience wrapper around ``assert_split_access_allowed``."""
    try:
        assert_split_access_allowed(
            split_name,
            path=path,
            training_mode=training_mode,
            validation_authorized=validation_authorized,
        )
        return True
    except SplitAccessDenied:
        return False
