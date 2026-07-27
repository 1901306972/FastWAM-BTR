"""Project-local artifact path and manifest helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from fastwam.cbar.hashing import canonical_json_sha256


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def relative_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def resolve_manifest_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def validate_self_hash(value: Mapping[str, Any], *, name: str) -> None:
    expected = str(value.get("manifest_sha256", ""))
    payload = {key: item for key, item in value.items() if key != "manifest_sha256"}
    if not expected or canonical_json_sha256(payload) != expected:
        raise ValueError(f"{name} self-hash mismatch")
