"""Stable hashing helpers for CBAR replay evidence.

The hashes in this module deliberately bind array dtype and shape in addition
to raw bytes.  They are evidence for exact replay, not approximate numerical
comparisons.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

try:  # torch is optional for lightweight tooling that only reads manifests.
    import torch
except ImportError:  # pragma: no cover - the FastWAM runtime always has torch.
    torch = None  # type: ignore[assignment]


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def file_sha256(path: str | Path, *, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def _jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return _jsonable(dataclasses.asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return {"__float__": "nan"}
        if math.isinf(value):
            return {"__float__": "inf" if value > 0 else "-inf"}
        return value
    raise TypeError(f"Value is not JSON serializable for a stable hash: {type(value)!r}")


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        _jsonable(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def canonical_json_sha256(value: Any) -> str:
    return sha256_bytes(canonical_json_bytes(value))


def _as_numpy_bytes(value: Any) -> tuple[str, tuple[int, ...], bytes]:
    if torch is not None and torch.is_tensor(value):
        tensor = value.detach().to(device="cpu").contiguous()
        raw = tensor.view(torch.uint8).numpy().tobytes(order="C")
        return str(tensor.dtype), tuple(int(dim) for dim in tensor.shape), raw

    array = np.asarray(value)
    if array.dtype.hasobject:
        raise TypeError("Object arrays cannot be used as exact replay evidence.")
    array = np.ascontiguousarray(array)
    return array.dtype.str, tuple(int(dim) for dim in array.shape), array.tobytes(order="C")


def array_sha256(value: Any) -> str:
    dtype, shape, raw = _as_numpy_bytes(value)
    digest = hashlib.sha256()
    digest.update(b"fastwam.cbar.array.v1\0")
    digest.update(dtype.encode("utf-8"))
    digest.update(b"\0")
    digest.update(canonical_json_bytes(shape))
    digest.update(b"\0")
    digest.update(raw)
    return digest.hexdigest()


def named_arrays_sha256(values: Mapping[str, Any] | None = None, /, **kwargs: Any) -> str:
    items = dict(values or {})
    overlap = set(items).intersection(kwargs)
    if overlap:
        raise ValueError(f"Duplicate named-array keys: {sorted(overlap)}")
    items.update(kwargs)

    digest = hashlib.sha256()
    digest.update(b"fastwam.cbar.named-arrays.v1\0")
    for name in sorted(items):
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(array_sha256(items[name]).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


def structure_sha256(value: Any) -> str:
    """Hash nested mappings/sequences/scalars/arrays without object reprs."""

    digest = hashlib.sha256()
    digest.update(b"fastwam.cbar.structure.v1\0")

    def update(item: Any) -> None:
        if torch is not None and torch.is_tensor(item):
            digest.update(b"tensor\0")
            digest.update(array_sha256(item).encode("ascii"))
            digest.update(b"\0")
            return
        if isinstance(item, np.ndarray):
            digest.update(b"ndarray\0")
            digest.update(array_sha256(item).encode("ascii"))
            digest.update(b"\0")
            return
        if isinstance(item, np.generic):
            update(item.item())
            return
        if dataclasses.is_dataclass(item):
            digest.update(b"dataclass\0")
            update(dataclasses.asdict(item))
            return
        if isinstance(item, Mapping):
            digest.update(b"mapping\0")
            for key in sorted(item, key=lambda candidate: str(candidate)):
                update(str(key))
                update(item[key])
            digest.update(b"end-mapping\0")
            return
        if isinstance(item, (list, tuple)):
            digest.update(b"sequence\0")
            digest.update(str(len(item)).encode("ascii"))
            digest.update(b"\0")
            for child in item:
                update(child)
            digest.update(b"end-sequence\0")
            return
        if isinstance(item, Path):
            update(str(item))
            return
        digest.update(b"scalar\0")
        digest.update(canonical_json_bytes(item))
        digest.update(b"\0")

    update(value)
    return digest.hexdigest()

