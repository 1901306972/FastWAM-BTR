#!/usr/bin/env python3
"""Fail-closed bindings between paired-eval manifests and runtime identities.

``paired_eval_runtime_identity.py`` defines the paired runtime identity. A
formal preregistration must additionally bind the exact bytes of the identity
JSON artifact.  Otherwise whitespace or duplicate-key edits can change the
file after preregistration while leaving its internal ``identity_sha256``
unchanged.

The manifest/provenance contract implemented here is deliberately small::

    artifacts.runtime_identity = {
        "path": "project/relative/runtime_identity.json",
        "sha256": "<SHA-256 of the exact JSON file bytes>",
        "identity_sha256": "<identity_sha256 stored inside that JSON>",
    }

Verification checks both hashes, rebuilds the identity from live files and the
live LIBERO catalogue, cross-binds its ordered task cohort to the manifest,
and can additionally cross-bind the evaluator's effective task list, text
embedding cache directory, and context length.  When provenance is supplied,
its binding must be an exact typed copy of the preregistered binding.

This module is side-effect free: it does not instantiate a simulator, model,
or CUDA context and never writes an artifact.  It is intended to be called at
launcher/validator preflight, again by the evaluator before model creation,
and independently by the post-run auditor.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.libero.btr_v3d.paired_eval_runtime_identity import (  # noqa: E402
    DEFAULT_RUNTIME_FILES,
    FORMAT_NAME,
    DescriptionResolver,
    RuntimeIdentityError,
    TaskRef,
    parse_tasks_text,
    resolve_libero_descriptions,
    verify_runtime_identity,
)


BINDING_FIELDS = frozenset({"path", "sha256", "identity_sha256"})
MAX_IDENTITY_FILE_BYTES = 16 * 1024 * 1024


class RuntimeIdentityBindingError(RuntimeIdentityError):
    """Raised when a manifest/artifact/provenance binding is not trustworthy."""


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _require_mapping(value: Any, *, field: str) -> Mapping[str, Any]:
    if type(value) is not dict:
        raise RuntimeIdentityBindingError(f"{field} must be a JSON object.")
    return value


def _canonical_project_relative_path(value: Any, *, project_root: Path) -> Path:
    if not isinstance(value, str) or not value:
        raise RuntimeIdentityBindingError(
            "artifacts.runtime_identity.path must be a non-empty string."
        )
    declared = Path(value)
    if declared.is_absolute():
        raise RuntimeIdentityBindingError(
            "artifacts.runtime_identity.path must be project-relative."
        )
    resolved = (project_root / declared).resolve()
    try:
        relative = resolved.relative_to(project_root)
    except ValueError as exc:
        raise RuntimeIdentityBindingError(
            "artifacts.runtime_identity.path escapes project_root: "
            f"{value!r}"
        ) from exc
    canonical = relative.as_posix()
    if value != canonical:
        raise RuntimeIdentityBindingError(
            "artifacts.runtime_identity.path must use its canonical project-relative "
            f"form: observed={value!r} expected={canonical!r}"
        )
    if not resolved.is_file():
        raise RuntimeIdentityBindingError(
            f"Missing runtime identity artifact: {resolved}"
        )
    return resolved


def _read_stable_identity_bytes(path: Path) -> bytes:
    """Read a bounded identity JSON and reject mutation during the read."""

    before = path.stat()
    if before.st_size > MAX_IDENTITY_FILE_BYTES:
        raise RuntimeIdentityBindingError(
            f"Runtime identity artifact is unexpectedly large: {before.st_size} bytes "
            f"> {MAX_IDENTITY_FILE_BYTES}: {path}"
        )
    with path.open("rb") as stream:
        data = stream.read(MAX_IDENTITY_FILE_BYTES + 1)
    after = path.stat()
    before_signature = (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
    )
    after_signature = (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    )
    if before_signature != after_signature or len(data) != after.st_size:
        raise RuntimeIdentityBindingError(
            f"Runtime identity artifact changed while being read: {path}"
        )
    if len(data) > MAX_IDENTITY_FILE_BYTES:
        raise RuntimeIdentityBindingError(
            f"Runtime identity artifact exceeds {MAX_IDENTITY_FILE_BYTES} bytes: {path}"
        )
    return data


def _decode_identity(data: bytes, *, path: Path) -> dict[str, Any]:
    def reject_duplicate_keys(
        pairs: list[tuple[str, Any]],
    ) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise RuntimeIdentityBindingError(
                    f"Duplicate JSON key {key!r} in runtime identity {path}."
                )
            result[key] = value
        return result

    try:
        payload = json.loads(
            data.decode("utf-8"), object_pairs_hook=reject_duplicate_keys
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeIdentityBindingError(
            f"Cannot decode runtime identity JSON {path}: {exc}"
        ) from exc
    if type(payload) is not dict:
        raise RuntimeIdentityBindingError(
            f"Runtime identity must be a JSON object: {path}"
        )
    return payload


def normalize_runtime_identity_binding(
    value: Any,
    *,
    project_root: str | Path = PROJECT_ROOT,
) -> tuple[dict[str, str], Path]:
    """Validate the exact three-field binding schema and resolve its path."""

    root = Path(project_root).resolve()
    binding = _require_mapping(value, field="artifacts.runtime_identity")
    if set(binding) != BINDING_FIELDS:
        raise RuntimeIdentityBindingError(
            "artifacts.runtime_identity fields mismatch: "
            f"observed={sorted(binding)} expected={sorted(BINDING_FIELDS)}"
        )
    path = _canonical_project_relative_path(binding["path"], project_root=root)
    for field in ("sha256", "identity_sha256"):
        if not _is_sha256(binding[field]):
            raise RuntimeIdentityBindingError(
                f"artifacts.runtime_identity.{field} must be a lowercase "
                "64-character SHA-256 digest."
            )
    return (
        {
            "path": str(binding["path"]),
            "sha256": str(binding["sha256"]),
            "identity_sha256": str(binding["identity_sha256"]),
        },
        path,
    )


def _coerce_tasks(value: Sequence[Any], *, field: str) -> list[TaskRef]:
    if not isinstance(value, (list, tuple)) or not value:
        raise RuntimeIdentityBindingError(f"{field} must be a non-empty task list.")
    tasks: list[TaskRef] = []
    seen: set[tuple[str, int]] = set()
    for index, item in enumerate(value):
        if isinstance(item, TaskRef):
            task = item
        else:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise RuntimeIdentityBindingError(
                    f"{field}[{index}] must be [suite, task_id], got {item!r}."
                )
            suite, task_id = item
            if not isinstance(suite, str) or not suite.strip():
                raise RuntimeIdentityBindingError(
                    f"{field}[{index}][0] must be a non-empty string."
                )
            if type(task_id) is not int or task_id < 0:
                raise RuntimeIdentityBindingError(
                    f"{field}[{index}][1] must be a non-negative JSON integer."
                )
            task = TaskRef(suite, task_id)
        key = (task.suite, task.task_id)
        if key in seen:
            raise RuntimeIdentityBindingError(
                f"Duplicate task in {field}: {task.suite}:{task.task_id}"
            )
        seen.add(key)
        tasks.append(task)
    return tasks


def _identity_tasks(payload: Mapping[str, Any]) -> list[TaskRef]:
    try:
        raw_tasks = payload["cohort"]["tasks"]
    except (KeyError, TypeError) as exc:
        raise RuntimeIdentityBindingError(
            f"Runtime identity has no valid cohort.tasks: {exc}"
        ) from exc
    if not isinstance(raw_tasks, list):
        raise RuntimeIdentityBindingError(
            "Runtime identity cohort.tasks must be a JSON list."
        )
    converted: list[list[Any]] = []
    for index, item in enumerate(raw_tasks):
        if type(item) is not dict or set(item) != {"suite", "task_id"}:
            raise RuntimeIdentityBindingError(
                "Runtime identity cohort task must contain exactly suite/task_id: "
                f"index={index} value={item!r}"
            )
        converted.append([item["suite"], item["task_id"]])
    return _coerce_tasks(converted, field="runtime_identity.cohort.tasks")


def _relative_runtime_directory(value: str | Path, *, project_root: Path) -> str:
    path = Path(os.path.expanduser(os.path.expandvars(str(value))))
    if not path.is_absolute():
        path = project_root / path
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(project_root)
    except ValueError as exc:
        raise RuntimeIdentityBindingError(
            f"Effective text-embedding cache is outside project_root: {resolved}"
        ) from exc
    return relative.as_posix()


def _task_pairs(tasks: Sequence[TaskRef]) -> list[list[Any]]:
    return [[task.suite, task.task_id] for task in tasks]


def create_runtime_identity_binding(
    identity_path: str | Path,
    *,
    project_root: str | Path = PROJECT_ROOT,
    description_resolver: DescriptionResolver = resolve_libero_descriptions,
    runtime_files: Mapping[str, str] = DEFAULT_RUNTIME_FILES,
) -> dict[str, str]:
    """Verify an identity artifact and return its preregistration binding."""

    root = Path(project_root).resolve()
    candidate = Path(identity_path)
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve()
    try:
        relative = resolved.relative_to(root).as_posix()
    except ValueError as exc:
        raise RuntimeIdentityBindingError(
            f"Runtime identity artifact must be inside project_root: {resolved}"
        ) from exc
    if not resolved.is_file():
        raise RuntimeIdentityBindingError(
            f"Missing runtime identity artifact: {resolved}"
        )
    data = _read_stable_identity_bytes(resolved)
    payload = _decode_identity(data, path=resolved)
    verify_runtime_identity(
        payload,
        project_root=root,
        description_resolver=description_resolver,
        runtime_files=runtime_files,
    )
    identity_sha256 = payload.get("identity_sha256")
    if not _is_sha256(identity_sha256):  # defensive; verify already enforces this
        raise RuntimeIdentityBindingError(
            "Verified runtime identity did not contain a valid identity_sha256."
        )
    return {
        "path": relative,
        "sha256": hashlib.sha256(data).hexdigest(),
        "identity_sha256": str(identity_sha256),
    }


def verify_runtime_identity_artifact(
    binding_value: Any,
    *,
    expected_tasks: Sequence[Any] | None = None,
    runtime_cache_dir: str | Path | None = None,
    runtime_context_length: int | None = None,
    project_root: str | Path = PROJECT_ROOT,
    description_resolver: DescriptionResolver = resolve_libero_descriptions,
    runtime_files: Mapping[str, str] = DEFAULT_RUNTIME_FILES,
) -> dict[str, Any]:
    """Verify both artifact hashes, live identity, and optional runtime inputs."""

    root = Path(project_root).resolve()
    binding, path = normalize_runtime_identity_binding(
        binding_value, project_root=root
    )
    data = _read_stable_identity_bytes(path)
    observed_file_sha256 = hashlib.sha256(data).hexdigest()
    if observed_file_sha256 != binding["sha256"]:
        raise RuntimeIdentityBindingError(
            "Runtime identity artifact file hash mismatch: "
            f"observed={observed_file_sha256} expected={binding['sha256']}"
        )
    payload = _decode_identity(data, path=path)
    observed_identity_sha256 = payload.get("identity_sha256")
    if observed_identity_sha256 != binding["identity_sha256"]:
        raise RuntimeIdentityBindingError(
            "Runtime identity internal hash does not match its manifest binding: "
            f"observed={observed_identity_sha256!r} "
            f"expected={binding['identity_sha256']!r}"
        )

    verification = verify_runtime_identity(
        payload,
        project_root=root,
        description_resolver=description_resolver,
        runtime_files=runtime_files,
    )
    identity_tasks = _identity_tasks(payload)
    if expected_tasks is not None:
        expected = _coerce_tasks(expected_tasks, field="expected_tasks")
        if identity_tasks != expected:
            raise RuntimeIdentityBindingError(
                "Runtime identity cohort does not exactly match the preregistered "
                f"cohort: identity={_task_pairs(identity_tasks)!r} "
                f"expected={_task_pairs(expected)!r}"
            )

    try:
        contract = payload["text_embedding_contract"]
        identity_cache_dir = str(contract["cache_directory"])
        identity_context_length = int(contract["context_length"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeIdentityBindingError(
            f"Malformed runtime identity text-embedding contract: {exc}"
        ) from exc
    if runtime_cache_dir is not None:
        effective_cache_dir = _relative_runtime_directory(
            runtime_cache_dir, project_root=root
        )
        if identity_cache_dir != effective_cache_dir:
            raise RuntimeIdentityBindingError(
                "Effective text-embedding cache directory is not the bound runtime "
                f"identity directory: observed={effective_cache_dir!r} "
                f"expected={identity_cache_dir!r}"
            )
    if runtime_context_length is not None:
        if type(runtime_context_length) is not int or runtime_context_length <= 0:
            raise RuntimeIdentityBindingError(
                "runtime_context_length must be a positive integer."
            )
        if identity_context_length != runtime_context_length:
            raise RuntimeIdentityBindingError(
                "Effective text context length is not the bound runtime identity "
                f"length: observed={runtime_context_length} "
                f"expected={identity_context_length}"
            )

    return {
        "artifact": binding,
        "format": FORMAT_NAME,
        "identity_sha256": binding["identity_sha256"],
        "task_count": len(identity_tasks),
        "tasks": _task_pairs(identity_tasks),
        "text_embedding_cache_directory": identity_cache_dir,
        "text_embedding_context_length": identity_context_length,
        "valid": verification.get("valid") is True,
    }


def verify_preregistered_runtime_identity(
    preregistration_value: Any,
    *,
    provenance_value: Any | None = None,
    runtime_tasks: Sequence[Any] | None = None,
    runtime_cache_dir: str | Path | None = None,
    runtime_context_length: int | None = None,
    project_root: str | Path = PROJECT_ROOT,
    description_resolver: DescriptionResolver = resolve_libero_descriptions,
    runtime_files: Mapping[str, str] = DEFAULT_RUNTIME_FILES,
) -> dict[str, Any]:
    """Verify the complete manifest -> artifact -> live runtime evidence chain."""

    preregistration = _require_mapping(
        preregistration_value, field="preregistration"
    )
    artifacts = _require_mapping(
        preregistration.get("artifacts"), field="preregistration.artifacts"
    )
    binding, _ = normalize_runtime_identity_binding(
        artifacts.get("runtime_identity"), project_root=project_root
    )

    cohort = _require_mapping(
        preregistration.get("cohort"), field="preregistration.cohort"
    )
    manifest_tasks = _coerce_tasks(
        cohort.get("tasks"), field="preregistration.cohort.tasks"
    )
    if runtime_tasks is not None:
        effective_tasks = _coerce_tasks(runtime_tasks, field="runtime_tasks")
        if effective_tasks != manifest_tasks:
            raise RuntimeIdentityBindingError(
                "Evaluator task list does not exactly match the preregistered cohort: "
                f"runtime={_task_pairs(effective_tasks)!r} "
                f"manifest={_task_pairs(manifest_tasks)!r}"
            )

    if provenance_value is not None:
        provenance = _require_mapping(provenance_value, field="provenance")
        provenance_artifacts = _require_mapping(
            provenance.get("artifacts"), field="provenance.artifacts"
        )
        observed_binding, _ = normalize_runtime_identity_binding(
            provenance_artifacts.get("runtime_identity"),
            project_root=project_root,
        )
        if observed_binding != binding:
            raise RuntimeIdentityBindingError(
                "provenance.artifacts.runtime_identity is not an exact copy of "
                "the preregistered binding."
            )

    return verify_runtime_identity_artifact(
        binding,
        expected_tasks=manifest_tasks,
        runtime_cache_dir=runtime_cache_dir,
        runtime_context_length=runtime_context_length,
        project_root=project_root,
        description_resolver=description_resolver,
        runtime_files=runtime_files,
    )


def _read_json_object(path: Path, *, field: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeIdentityBindingError(f"Cannot read {field} {path}: {exc}") from exc
    if type(value) is not dict:
        raise RuntimeIdentityBindingError(f"{field} must be a JSON object: {path}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    bind_parser = subparsers.add_parser(
        "bind", help="Verify an identity JSON and print its three-field binding."
    )
    bind_parser.add_argument("--identity", required=True, type=Path)
    bind_parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)

    verify_parser = subparsers.add_parser(
        "verify-preregistration",
        help="Verify a preregistration's runtime identity and optional provenance.",
    )
    verify_parser.add_argument("--preregistration", required=True, type=Path)
    verify_parser.add_argument("--provenance", type=Path, default=None)
    verify_parser.add_argument("--runtime-tasks", default=None)
    verify_parser.add_argument("--runtime-cache-dir", type=Path, default=None)
    verify_parser.add_argument("--runtime-context-length", type=int, default=None)
    verify_parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)

    args = parser.parse_args()
    try:
        if args.command == "bind":
            result: Mapping[str, Any] = create_runtime_identity_binding(
                args.identity,
                project_root=args.project_root,
            )
        else:
            preregistration = _read_json_object(
                args.preregistration, field="preregistration"
            )
            provenance = (
                None
                if args.provenance is None
                else _read_json_object(args.provenance, field="provenance")
            )
            runtime_tasks = (
                None
                if args.runtime_tasks is None
                else parse_tasks_text(args.runtime_tasks)
            )
            result = verify_preregistered_runtime_identity(
                preregistration,
                provenance_value=provenance,
                runtime_tasks=runtime_tasks,
                runtime_cache_dir=args.runtime_cache_dir,
                runtime_context_length=args.runtime_context_length,
                project_root=args.project_root,
            )
        print(json.dumps(result, indent=2, sort_keys=True))
    except (RuntimeIdentityError, ValueError) as exc:
        parser.exit(2, f"runtime identity binding error: {exc}\n")


if __name__ == "__main__":
    main()
