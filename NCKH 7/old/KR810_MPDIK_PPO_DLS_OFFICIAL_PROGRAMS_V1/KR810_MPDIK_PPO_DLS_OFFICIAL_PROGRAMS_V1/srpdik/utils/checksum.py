"""Deterministic SHA256 helpers for files and JSON-serializable config payloads."""

import hashlib
import json
from pathlib import Path
from typing import Any, Union

_CHUNK_BYTES = 1 << 20


def sha256_file(path: Union[str, Path]) -> str:
    """SHA256 hex digest of a file's bytes, read in chunks."""
    digest = hashlib.sha256()
    with open(Path(path), "rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    """SHA256 hex digest of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_payload(payload: Any) -> str:
    """SHA256 hex digest of any JSON-serializable payload.

    Serialization is canonical (sorted keys, compact separators) so that two logically equal
    configs always hash identically regardless of key insertion order or whitespace.
    """
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return sha256_text(canonical)
