"""Crash-resumable JSONL journals and atomic self-hashed manifests."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

from .hashing import canonical_json_sha256


class ResumableJsonlLog:
    def __init__(self, path: str | Path, *, id_field: str = "record_id") -> None:
        self.path = Path(path)
        self.id_field = str(id_field)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def records(self, *, recover_trailing_partial: bool = True) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        lines = self.path.read_bytes().splitlines()
        output: list[dict[str, Any]] = []
        for index, raw in enumerate(lines):
            if not raw.strip():
                continue
            try:
                value = json.loads(raw)
            except json.JSONDecodeError:
                if recover_trailing_partial and index == len(lines) - 1:
                    break
                raise
            if not isinstance(value, dict):
                raise ValueError(f"JSONL record {index + 1} is not an object")
            output.append(value)
        return output

    def completed_ids(self) -> set[str]:
        return {
            str(record[self.id_field])
            for record in self.records()
            if self.id_field in record
        }

    def _recover_append_boundary(self) -> bool:
        """Truncate one crash-torn final record and report newline status."""

        if not self.path.exists() or self.path.stat().st_size == 0:
            return True
        raw = self.path.read_bytes()
        lines = raw.splitlines(keepends=True)
        offset = 0
        for index, line in enumerate(lines):
            content = line.rstrip(b"\r\n")
            if not content.strip():
                offset += len(line)
                continue
            try:
                value = json.loads(content)
            except json.JSONDecodeError:
                if index != len(lines) - 1:
                    raise
                descriptor = os.open(self.path, os.O_WRONLY)
                try:
                    os.ftruncate(descriptor, offset)
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
                return offset == 0 or raw[offset - 1 : offset] == b"\n"
            if not isinstance(value, dict):
                raise ValueError(f"JSONL record {index + 1} is not an object")
            offset += len(line)
        return raw.endswith(b"\n")

    def append(self, record: Mapping[str, Any]) -> None:
        if self.id_field not in record:
            raise ValueError(f"JSONL record is missing id field {self.id_field!r}")
        payload = json.dumps(
            dict(record),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8") + b"\n"
        if not self._recover_append_boundary():
            payload = b"\n" + payload
        descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            os.write(descriptor, payload)
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def write_manifest_atomic(
    path: str | Path,
    payload: Mapping[str, Any],
    *,
    overwrite: bool = False,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite manifest: {target}")
    manifest = dict(payload)
    manifest.setdefault("format", "fastwam.cbar.manifest.v1")
    manifest.setdefault("created_at_unix", time.time())
    manifest["manifest_sha256"] = canonical_json_sha256(manifest)
    encoded = json.dumps(
        manifest,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ).encode("utf-8")
    with tempfile.NamedTemporaryFile(
        dir=target.parent, prefix=f".{target.name}-", suffix=".tmp", delete=False
    ) as stream:
        temporary = Path(stream.name)
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def summarize_records(records: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    summary = {"total": 0, "valid": 0, "invalid": 0}
    for record in records:
        summary["total"] += 1
        if record.get("valid") is True:
            summary["valid"] += 1
        else:
            summary["invalid"] += 1
    return summary
