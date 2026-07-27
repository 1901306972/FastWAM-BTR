#!/usr/bin/env python3
"""Build and verify a complete local runtime identity for paired LIBERO runs.

The payload produced here is deliberately separate from a cohort manifest.  A
future preregistration can bind this JSON file (and its ``identity_sha256``)
without teaching the evaluation runtime how to discover prompts or transitive
code dependencies.  The payload contains no timestamps or absolute paths, so
the same workspace contents produce byte-identical JSON on every machine.

This helper does not instantiate a simulator.  It asks the LIBERO benchmark
catalogue for each task description, expands ``DEFAULT_PROMPT``, and binds the
exact cached text-embedding bytes selected by the production filename rule.
Verification rebuilds the payload from the live benchmark catalogue and live
files; missing or changed content fails closed.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import io
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[3]
FORMAT_NAME = "fastwam.paired_eval.runtime_identity.v1"
SCHEMA_VERSION = 1
PROMPT_SOURCE_LABEL = "robot_video_dataset_prompt"
PROMPT_SOURCE_PATH = "src/fastwam/datasets/lerobot/robot_video_dataset.py"
PROMPT_SYMBOL = "DEFAULT_PROMPT"
CACHE_FILENAME_TEMPLATE = (
    "{prompt_sha256}.t5_len{context_length}.wan22ti2v5b.pt"
)

# This is an explicit, reviewable contract rather than an import-time module
# walk.  Static import walks miss Hydra targets and may add environment-specific
# optional imports.  These files cover the paired evaluator, prompt/cache path,
# policy construction, processor, normalization, seeding, and configured data
# transforms used by the LIBERO deployment path.
DEFAULT_RUNTIME_FILES: Mapping[str, str] = {
    "action_dit": "src/fastwam/models/wan22/action_dit.py",
    "action_ensembler": "experiments/libero/fastwam_baseline/action_ensembler.py",
    "action_state_merger": (
        "src/fastwam/datasets/lerobot/transforms/action_state_merger.py"
    ),
    "base_processor": "src/fastwam/datasets/lerobot/processors/base_processor.py",
    "btr_net": "src/fastwam/btr_net.py",
    "dataset_utils": "src/fastwam/datasets/dataset_utils.py",
    "eval_libero_single": "experiments/libero/fastwam_baseline/eval_libero_single.py",
    "fastwam_model": "src/fastwam/models/wan22/fastwam.py",
    "fastwam_model_config": "configs/model/fastwam.yaml",
    "fastwam_processor": (
        "src/fastwam/datasets/lerobot/processors/fastwam_processor.py"
    ),
    "fastwam_runtime": "src/fastwam/runtime.py",
    "image_transform": "src/fastwam/datasets/lerobot/transforms/image.py",
    "libero_data_config": "configs/data/libero_2cam.yaml",
    "libero_task_config": "configs/task/libero_uncond_2cam224_1e-4.yaml",
    "libero_utils": "experiments/libero/fastwam_baseline/libero_utils.py",
    "logging_config": "src/fastwam/utils/logging_config.py",
    "mot": "src/fastwam/models/wan22/mot.py",
    "normalizer": "src/fastwam/datasets/lerobot/utils/normalizer.py",
    "paired_eval_runtime_binding": (
        "experiments/libero/btr_v3d/paired_eval_runtime_binding.py"
    ),
    "paired_eval_runtime_identity": (
        "experiments/libero/btr_v3d/paired_eval_runtime_identity.py"
    ),
    "pytorch_utils": "src/fastwam/utils/pytorch_utils.py",
    PROMPT_SOURCE_LABEL: PROMPT_SOURCE_PATH,
    "sim_libero_config": "configs/sim_libero.yaml",
    "stress_eval": "experiments/libero/btr_v3d/stress_eval.py",
    "train_config": "configs/train.yaml",
    "video_io": "src/fastwam/utils/video_io.py",
    "wan22_loader": "src/fastwam/models/wan22/helpers/loader.py",
    "wan22_scheduler": (
        "src/fastwam/models/wan22/schedulers/scheduler_continuous.py"
    ),
}


class RuntimeIdentityError(RuntimeError):
    """Raised when identity construction or verification cannot be trusted."""


@dataclass(frozen=True)
class TaskRef:
    suite: str
    task_id: int

    def __post_init__(self) -> None:
        suite = str(self.suite).strip()
        if not suite:
            raise ValueError("Task suite must be non-empty.")
        if int(self.task_id) < 0:
            raise ValueError(f"Task id must be non-negative, got {self.task_id}.")
        object.__setattr__(self, "suite", suite)
        object.__setattr__(self, "task_id", int(self.task_id))


DescriptionResolver = Callable[[Sequence[TaskRef]], Sequence[str]]


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _payload_hash(payload: Mapping[str, Any]) -> str:
    unhashed = dict(payload)
    unhashed.pop("identity_sha256", None)
    return _sha256_bytes(_canonical_json_bytes(unhashed))


def render_identity_json(payload: Mapping[str, Any]) -> str:
    """Return the stable on-disk representation used by future manifests."""

    return json.dumps(
        payload,
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    ) + "\n"


def _project_relative_path(path: Path, project_root: Path) -> str:
    root = project_root.resolve()
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(root)
    except ValueError as exc:
        raise RuntimeIdentityError(
            f"Runtime identity only accepts files inside project_root={root}: {resolved}"
        ) from exc
    return relative.as_posix()


def _resolve_project_file(path_text: str | Path, project_root: Path) -> Path:
    path = Path(os.path.expanduser(os.path.expandvars(str(path_text))))
    if not path.is_absolute():
        path = project_root / path
    resolved = path.resolve()
    _project_relative_path(resolved, project_root)
    if not resolved.is_file():
        raise RuntimeIdentityError(f"Missing required runtime file: {resolved}")
    return resolved


def _file_record(path: Path, project_root: Path) -> dict[str, Any]:
    """Hash one file and reject a concurrent mutation during the read."""

    before = path.stat()
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    after = path.stat()
    stable_fields_before = (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
    )
    stable_fields_after = (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    )
    if stable_fields_before != stable_fields_after or size != after.st_size:
        raise RuntimeIdentityError(f"File changed while hashing: {path}")
    return {
        "path": _project_relative_path(path, project_root),
        "sha256": digest.hexdigest(),
        "size": int(size),
    }


def _extract_default_prompt(prompt_source: Path) -> str:
    try:
        module = ast.parse(prompt_source.read_text(encoding="utf-8"))
    except (OSError, SyntaxError) as exc:
        raise RuntimeIdentityError(
            f"Cannot parse prompt source {prompt_source}: {exc}"
        ) from exc

    values: list[str] = []
    for node in module.body:
        targets: list[ast.expr] = []
        value_node: ast.expr | None = None
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
            value_node = node.value
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
            value_node = node.value
        if not any(
            isinstance(target, ast.Name) and target.id == PROMPT_SYMBOL
            for target in targets
        ):
            continue
        if not isinstance(value_node, ast.Constant) or not isinstance(
            value_node.value, str
        ):
            raise RuntimeIdentityError(
                f"{PROMPT_SYMBOL} must remain a literal string in {prompt_source}."
            )
        values.append(value_node.value)

    if len(values) != 1:
        raise RuntimeIdentityError(
            f"Expected exactly one literal {PROMPT_SYMBOL} in {prompt_source}, "
            f"found {len(values)}."
        )
    if "{task}" not in values[0]:
        raise RuntimeIdentityError(
            f"{PROMPT_SYMBOL} no longer contains the required {{task}} field."
        )
    return values[0]


def parse_tasks_text(value: str) -> list[TaskRef]:
    """Parse ``suite:1,suite:3-5`` while preserving declared order."""

    tasks: list[TaskRef] = []
    for raw_item in str(value).split(","):
        item = raw_item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(
                f"Invalid task spec {item!r}; expected suite:id or suite:start-end."
            )
        suite, selector = (part.strip() for part in item.split(":", 1))
        if "-" in selector:
            start_text, end_text = (
                part.strip() for part in selector.split("-", 1)
            )
            start = int(start_text)
            end = int(end_text)
            if end < start:
                raise ValueError(f"Descending task range is not allowed: {item!r}")
            task_ids = range(start, end + 1)
        else:
            task_ids = (int(selector),)
        tasks.extend(TaskRef(suite, task_id) for task_id in task_ids)
    return _validate_tasks(tasks)


def tasks_from_cohort_json(path: Path) -> list[TaskRef]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read cohort JSON {path}: {exc}") from exc
    if isinstance(payload, dict) and isinstance(payload.get("cohort"), dict):
        raw_tasks = payload["cohort"].get("tasks")
    elif isinstance(payload, dict):
        raw_tasks = payload.get("tasks")
    else:
        raw_tasks = payload
    if not isinstance(raw_tasks, list):
        raise ValueError(
            f"Cohort JSON must contain a task list at cohort.tasks or tasks: {path}"
        )

    tasks: list[TaskRef] = []
    for index, item in enumerate(raw_tasks):
        if isinstance(item, (list, tuple)) and len(item) == 2:
            suite, task_id = item
        elif isinstance(item, dict) and set(item) >= {"suite", "task_id"}:
            suite, task_id = item["suite"], item["task_id"]
        else:
            raise ValueError(f"Invalid cohort task at index {index}: {item!r}")
        tasks.append(TaskRef(str(suite), int(task_id)))
    return _validate_tasks(tasks)


def _validate_tasks(tasks: Sequence[TaskRef]) -> list[TaskRef]:
    result = list(tasks)
    if not result:
        raise ValueError("At least one cohort task is required.")
    seen: set[tuple[str, int]] = set()
    for task in result:
        key = (task.suite, task.task_id)
        if key in seen:
            raise ValueError(f"Duplicate cohort task: {task.suite}:{task.task_id}")
        seen.add(key)
    return result


def resolve_libero_descriptions(tasks: Sequence[TaskRef]) -> list[str]:
    """Resolve task descriptions without constructing simulator environments."""

    try:
        from libero.libero import benchmark
    except Exception as exc:  # pragma: no cover - environment-specific import
        raise RuntimeIdentityError(f"Cannot import LIBERO benchmark catalogue: {exc}") from exc

    benchmark_dict = benchmark.get_benchmark_dict()
    suites: dict[str, Any] = {}
    descriptions: list[str] = []
    for task_ref in tasks:
        if task_ref.suite not in benchmark_dict:
            raise RuntimeIdentityError(f"Unknown LIBERO suite: {task_ref.suite}")
        if task_ref.suite not in suites:
            # LIBERO benchmark constructors print task-order diagnostics to
            # stdout.  Suppress that library chatter so CLI build-to-stdout is
            # a valid JSON stream rather than JSON preceded by log lines.
            with contextlib.redirect_stdout(io.StringIO()):
                suites[task_ref.suite] = benchmark_dict[task_ref.suite]()
        suite = suites[task_ref.suite]
        if task_ref.task_id >= int(suite.n_tasks):
            raise RuntimeIdentityError(
                f"Task id out of range for {task_ref.suite}: {task_ref.task_id} "
                f">= {suite.n_tasks}"
            )
        description = str(suite.get_task(task_ref.task_id).language)
        if not description:
            raise RuntimeIdentityError(
                f"Empty task description for {task_ref.suite}:{task_ref.task_id}"
            )
        descriptions.append(description)
    return descriptions


def build_runtime_identity(
    *,
    tasks: Sequence[TaskRef],
    cache_dir: str | Path,
    context_length: int,
    project_root: str | Path = PROJECT_ROOT,
    description_resolver: DescriptionResolver = resolve_libero_descriptions,
    runtime_files: Mapping[str, str] = DEFAULT_RUNTIME_FILES,
) -> dict[str, Any]:
    """Build the complete deterministic identity payload from live contents."""

    root = Path(project_root).resolve()
    task_refs = _validate_tasks(tasks)
    context_length = int(context_length)
    if context_length <= 0:
        raise ValueError(f"context_length must be positive, got {context_length}")

    cache_path = Path(os.path.expanduser(os.path.expandvars(str(cache_dir))))
    if not cache_path.is_absolute():
        cache_path = root / cache_path
    cache_path = cache_path.resolve()
    cache_relative = _project_relative_path(cache_path, root)
    if not cache_path.is_dir():
        raise RuntimeIdentityError(f"Missing text-embedding cache directory: {cache_path}")

    resolved_runtime_files: list[dict[str, Any]] = []
    for label in sorted(runtime_files):
        if not str(label).strip():
            raise ValueError("Runtime dependency labels must be non-empty.")
        path = _resolve_project_file(runtime_files[label], root)
        resolved_runtime_files.append(
            {"label": str(label), **_file_record(path, root)}
        )

    prompt_entries = [
        entry
        for entry in resolved_runtime_files
        if entry["label"] == PROMPT_SOURCE_LABEL
    ]
    if len(prompt_entries) != 1:
        raise RuntimeIdentityError(
            f"runtime_files must bind exactly one {PROMPT_SOURCE_LABEL!r}."
        )
    prompt_source = root / prompt_entries[0]["path"]
    prompt_template = _extract_default_prompt(prompt_source)

    descriptions = list(description_resolver(task_refs))
    if len(descriptions) != len(task_refs):
        raise RuntimeIdentityError(
            "Description resolver returned the wrong number of task descriptions: "
            f"{len(descriptions)} != {len(task_refs)}"
        )

    task_bindings: list[dict[str, Any]] = []
    for ordinal, (task_ref, description_value) in enumerate(
        zip(task_refs, descriptions)
    ):
        description = str(description_value)
        if not description:
            raise RuntimeIdentityError(
                f"Empty task description for {task_ref.suite}:{task_ref.task_id}"
            )
        try:
            prompt = prompt_template.format(task=description)
        except (KeyError, IndexError, ValueError) as exc:
            raise RuntimeIdentityError(
                f"Cannot expand {PROMPT_SYMBOL} for "
                f"{task_ref.suite}:{task_ref.task_id}: {exc}"
            ) from exc
        prompt_sha = _sha256_bytes(prompt.encode("utf-8"))
        cache_filename = CACHE_FILENAME_TEMPLATE.format(
            prompt_sha256=prompt_sha,
            context_length=context_length,
        )
        embedding_path = cache_path / cache_filename
        if not embedding_path.is_file():
            raise RuntimeIdentityError(
                "Missing cached text embedding for "
                f"{task_ref.suite}:{task_ref.task_id}: {embedding_path}"
            )
        task_bindings.append(
            {
                "cache_file": _file_record(embedding_path, root),
                "description": description,
                "description_sha256": _sha256_bytes(description.encode("utf-8")),
                "ordinal": int(ordinal),
                "prompt": prompt,
                "prompt_sha256": prompt_sha,
                "suite": task_ref.suite,
                "task_id": task_ref.task_id,
            }
        )

    payload: dict[str, Any] = {
        "cohort": {
            "task_count": len(task_refs),
            "tasks": [
                {"suite": task.suite, "task_id": task.task_id}
                for task in task_refs
            ],
        },
        "format": FORMAT_NAME,
        "runtime_file_count": len(resolved_runtime_files),
        "runtime_files": resolved_runtime_files,
        "schema_version": SCHEMA_VERSION,
        "task_bindings": task_bindings,
        "text_embedding_contract": {
            "cache_directory": cache_relative,
            "cache_filename_template": CACHE_FILENAME_TEMPLATE,
            "context_length": context_length,
            "prompt_source_label": PROMPT_SOURCE_LABEL,
            "prompt_symbol": PROMPT_SYMBOL,
            "prompt_template": prompt_template,
            "prompt_template_sha256": _sha256_bytes(
                prompt_template.encode("utf-8")
            ),
        },
    }
    payload["identity_sha256"] = _payload_hash(payload)
    return payload


def _first_difference(expected: Any, observed: Any, path: str = "$") -> str | None:
    if type(expected) is not type(observed):
        return f"{path}: type {type(expected).__name__} != {type(observed).__name__}"
    if isinstance(expected, dict):
        expected_keys = set(expected)
        observed_keys = set(observed)
        if expected_keys != observed_keys:
            return (
                f"{path}: keys differ; missing={sorted(expected_keys - observed_keys)} "
                f"extra={sorted(observed_keys - expected_keys)}"
            )
        for key in sorted(expected):
            difference = _first_difference(
                expected[key], observed[key], f"{path}.{key}"
            )
            if difference is not None:
                return difference
        return None
    if isinstance(expected, list):
        if len(expected) != len(observed):
            return f"{path}: length {len(expected)} != {len(observed)}"
        for index, (expected_item, observed_item) in enumerate(
            zip(expected, observed)
        ):
            difference = _first_difference(
                expected_item, observed_item, f"{path}[{index}]"
            )
            if difference is not None:
                return difference
        return None
    if expected != observed:
        expected_text = repr(expected)
        observed_text = repr(observed)
        return f"{path}: {expected_text[:180]} != {observed_text[:180]}"
    return None


def verify_runtime_identity(
    expected: Mapping[str, Any],
    *,
    project_root: str | Path = PROJECT_ROOT,
    description_resolver: DescriptionResolver = resolve_libero_descriptions,
    runtime_files: Mapping[str, str] = DEFAULT_RUNTIME_FILES,
) -> dict[str, Any]:
    """Rebuild an identity from live state and fail on the first drift."""

    if expected.get("format") != FORMAT_NAME:
        raise RuntimeIdentityError(
            f"Unexpected runtime identity format: {expected.get('format')!r}"
        )
    if type(expected.get("schema_version")) is not int or expected.get(
        "schema_version"
    ) != SCHEMA_VERSION:
        raise RuntimeIdentityError(
            f"Unsupported schema_version: {expected.get('schema_version')!r}"
        )
    stored_hash = expected.get("identity_sha256")
    if not isinstance(stored_hash, str) or len(stored_hash) != 64:
        raise RuntimeIdentityError("Missing or malformed identity_sha256.")
    recomputed_hash = _payload_hash(expected)
    if recomputed_hash != stored_hash:
        raise RuntimeIdentityError(
            "Runtime identity JSON self-hash mismatch: "
            f"stored={stored_hash} recomputed={recomputed_hash}"
        )

    try:
        raw_tasks = expected["cohort"]["tasks"]
        contract = expected["text_embedding_contract"]
        tasks = [
            TaskRef(str(item["suite"]), int(item["task_id"]))
            for item in raw_tasks
        ]
        cache_dir = str(contract["cache_directory"])
        context_length = int(contract["context_length"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeIdentityError(f"Malformed runtime identity payload: {exc}") from exc

    observed = build_runtime_identity(
        tasks=tasks,
        cache_dir=cache_dir,
        context_length=context_length,
        project_root=project_root,
        description_resolver=description_resolver,
        runtime_files=runtime_files,
    )
    expected_contents = dict(expected)
    expected_contents.pop("identity_sha256", None)
    observed_contents = dict(observed)
    observed_contents.pop("identity_sha256", None)
    difference = _first_difference(expected_contents, observed_contents)
    if difference is not None:
        raise RuntimeIdentityError(f"Runtime identity drift detected at {difference}")
    return {
        "format": FORMAT_NAME,
        "identity_sha256": stored_hash,
        "task_count": len(tasks),
        "valid": True,
    }


def load_runtime_identity(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeIdentityError(f"Cannot read runtime identity {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise RuntimeIdentityError(f"Runtime identity must be a JSON object: {path}")
    return payload


def _write_identity(path: Path, payload: Mapping[str, Any], overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite runtime identity: {path}; pass --overwrite explicitly."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_identity_json(payload), encoding="utf-8")


def _tasks_from_args(args: argparse.Namespace) -> list[TaskRef]:
    if args.tasks is not None:
        return parse_tasks_text(args.tasks)
    assert args.cohort_json is not None
    return tasks_from_cohort_json(args.cohort_json)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build or verify a deterministic paired-eval runtime identity."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build")
    task_group = build_parser.add_mutually_exclusive_group(required=True)
    task_group.add_argument(
        "--tasks", help="Ordered task spec, e.g. libero_spatial:5-9,libero_10:5-9"
    )
    task_group.add_argument("--cohort-json", type=Path)
    build_parser.add_argument("--cache-dir", required=True, type=Path)
    build_parser.add_argument("--context-length", required=True, type=int)
    build_parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    build_parser.add_argument("--output", type=Path, default=None)
    build_parser.add_argument("--overwrite", action="store_true")

    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("--identity", required=True, type=Path)
    verify_parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)

    args = parser.parse_args()
    try:
        if args.command == "build":
            payload = build_runtime_identity(
                tasks=_tasks_from_args(args),
                cache_dir=args.cache_dir,
                context_length=args.context_length,
                project_root=args.project_root,
            )
            if args.output is None:
                sys.stdout.write(render_identity_json(payload))
            else:
                _write_identity(args.output, payload, overwrite=args.overwrite)
                print(
                    json.dumps(
                        {
                            "identity_sha256": payload["identity_sha256"],
                            "output": str(args.output),
                            "task_count": payload["cohort"]["task_count"],
                        },
                        sort_keys=True,
                    )
                )
        else:
            result = verify_runtime_identity(
                load_runtime_identity(args.identity),
                project_root=args.project_root,
            )
            print(json.dumps(result, sort_keys=True))
    except (RuntimeIdentityError, ValueError, FileExistsError) as exc:
        parser.exit(2, f"runtime identity error: {exc}\n")


if __name__ == "__main__":
    main()
