"""JSON config loading with fail-closed error reporting."""

import json
from pathlib import Path
from typing import Union

from srpdik.exceptions import SRPDIKConfigError


def load_json(path: Union[str, Path]) -> dict:
    """Load a single JSON file from disk into a plain dict.

    Raises SRPDIKConfigError if the file is missing, unreadable, not valid JSON, or does not
    decode to a JSON object.
    """
    config_path = Path(path)
    if not config_path.is_file():
        raise SRPDIKConfigError(f"config file not found: {config_path}")

    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SRPDIKConfigError(f"could not read config file: {config_path}") from exc

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SRPDIKConfigError(f"invalid JSON in config file: {config_path} ({exc})") from exc

    if not isinstance(parsed, dict):
        raise SRPDIKConfigError(f"config file must decode to a JSON object: {config_path}")
    return parsed


def dump_json(path: Union[str, Path], payload: dict) -> None:
    """Write ``payload`` as sorted, indented UTF-8 JSON, creating parent directories."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
