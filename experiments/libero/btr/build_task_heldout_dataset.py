#!/usr/bin/env python3
"""Build strict 0-5 train / 6-7 development BTR data from baseline traces."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.libero.btr.build_boundary_dataset import (  # noqa: E402
    apply_label_repair,
)


DEFAULT_MANIFEST = (
    PROJECT_ROOT
    / "experiments/libero/btr/manifests/dataset_manifest.json"
)
FEATURES = ("jump", "jerk", "dirconf", "gtrans", "ijerk")
OUTPUT_COLUMNS = (
    *FEATURES,
    "harmful",
    "intentional",
    "source",
    "suite",
    "task",
    "trial",
    "bound_idx",
    "condition",
    "ep_success",
    "ep_len",
    "replan",
    "obs_jitter",
    "episode_id",
    "boundary_id",
    "label_region",
    "collection_id",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _condition_key(row: dict[str, str]) -> str:
    key = (int(float(row["replan"])), int(float(row["obs_jitter"])))
    if key == (10, 0):
        return "clean"
    if key == (5, 8):
        return "stress"
    raise ValueError(f"Unexpected condition replan/obs_jitter={key}")


def _episode_key(row: dict[str, str]) -> tuple[str, int, str, int]:
    return (
        str(row["suite"]),
        int(row["task"]),
        _condition_key(row),
        int(row["trial"]),
    )


def _load_p1(manifest: dict[str, Any]) -> dict[tuple[str, int, str, int], list[dict[str, str]]]:
    grouped: dict[tuple[str, int, str, int], list[dict[str, str]]] = defaultdict(list)
    for name in ("p1_train", "p1_development"):
        for row in _read_csv(_resolve(manifest["inputs"][name]["path"])):
            copied = dict(row)
            copied["_collection_id"] = "libero_source_boundaries"
            grouped[_episode_key(copied)].append(copied)
    return grouped


def _load_p3(
    manifest: dict[str, Any],
) -> dict[tuple[str, int, str, int], list[dict[str, str]]]:
    grouped: dict[tuple[str, int, str, int], list[dict[str, str]]] = defaultdict(list)
    for condition in ("clean", "stress"):
        boundaries = _read_csv(
            _resolve(manifest["inputs"][f"p3_{condition}_boundaries"]["path"])
        )
        trials = _read_csv(
            _resolve(manifest["inputs"][f"p3_{condition}_trials"]["path"])
        )
        trial_by_key: dict[tuple[str, int, int], dict[str, str]] = {}
        for trial in trials:
            if trial["method"] != "none":
                continue
            key = (trial["suite"], int(trial["task"]), int(trial["trial"]))
            if key in trial_by_key:
                raise ValueError(f"Duplicate P3 baseline trial: {key}")
            trial_by_key[key] = trial

        for row in boundaries:
            if row["method"] != "none":
                continue
            key3 = (row["suite"], int(row["task"]), int(row["trial"]))
            trial = trial_by_key.get(key3)
            if trial is None:
                raise ValueError(f"P3 boundary has no baseline trial: {key3}")
            if int(float(row["ep_success"])) != int(trial["success"]):
                raise ValueError(f"P3 outcome mismatch: {key3}")
            if int(float(row["ep_len"])) != int(trial["ep_len"]):
                raise ValueError(f"P3 episode-length mismatch: {key3}")
            copied = dict(row)
            copied["_collection_id"] = "libero_source_rollouts_baseline"
            key = _episode_key(copied)
            if key[2] != condition:
                raise ValueError(f"P3 condition mismatch: {key}")
            grouped[key].append(copied)
    return grouped


def _label_region(row: dict[str, Any], harmful: int, intentional: int) -> str:
    jump = float(row["jump"])
    dirconf = float(row["dirconf"])
    gtrans = float(row["gtrans"])
    if gtrans > 0.3:
        return "intentional_gripper_transition"
    if jump > 0.2 and dirconf < 0.5:
        return "intentional_aligned_jump"
    if jump > 0.5 and dirconf >= 0.5 and row["source"] == "stress_outcome":
        return "intentional_large_conflict_stress"
    if harmful and jump < 0.2:
        return "harmful_small_jump_outcome"
    if harmful and 0.2 <= jump <= 0.5 and dirconf >= 0.5 and gtrans <= 0.3:
        return "harmful_mid_jump_conflict"
    if harmful:
        return "harmful_other_outcome"
    if intentional:
        return "intentional_other"
    return "benign"


def _select_raw_rows(
    manifest: dict[str, Any],
    split: str,
    tasks: list[int],
    p1: dict[tuple[str, int, str, int], list[dict[str, str]]],
    p3: dict[tuple[str, int, str, int], list[dict[str, str]]],
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    trial_ids = [int(value) for value in manifest["partition"]["trial_ids"]]
    for suite in manifest["partition"]["suites"]:
        for task in tasks:
            for condition_name, condition in manifest["conditions"].items():
                for trial in trial_ids:
                    key = (suite, task, condition_name, trial)
                    sources = [source for source in (p1, p3) if key in source]
                    if len(sources) != 1:
                        raise ValueError(
                            f"Expected exactly one baseline source for {key}, found {len(sources)}"
                        )
                    episode_rows = sorted(
                        sources[0][key], key=lambda row: int(row["bound_idx"])
                    )
                    indices = [int(row["bound_idx"]) for row in episode_rows]
                    if indices != list(range(len(indices))):
                        raise ValueError(f"Non-contiguous boundary indices for {key}: {indices}")
                    outcomes = {int(float(row["ep_success"])) for row in episode_rows}
                    lengths = {int(float(row["ep_len"])) for row in episode_rows}
                    collections = {row["_collection_id"] for row in episode_rows}
                    if len(outcomes) != 1 or len(lengths) != 1 or len(collections) != 1:
                        raise ValueError(f"Inconsistent episode metadata for {key}")
                    for row in episode_rows:
                        if row["source"] != condition["source"]:
                            raise ValueError(f"Unexpected label source for {key}: {row['source']}")
                        if int(float(row["replan"])) != int(condition["replan"]):
                            raise ValueError(f"Unexpected replan for {key}")
                        if int(float(row["obs_jitter"])) != int(condition["obs_jitter"]):
                            raise ValueError(f"Unexpected observation jitter for {key}")
                        if not all(math.isfinite(float(row[name])) for name in FEATURES):
                            raise ValueError(f"Non-finite feature for {key}")
                    rows.extend(episode_rows)
    return rows


def _apply_labels(
    raw_rows: list[dict[str, str]], split: str, manifest: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    harmful0 = np.asarray(
        [int(float(row["ep_success"])) == 0 for row in raw_rows], dtype=np.float32
    )
    source = np.asarray([row["source"] for row in raw_rows], dtype=object)
    harmful, intentional, repair_counts = apply_label_repair(
        harmful0,
        np.zeros(len(raw_rows), dtype=np.float32),
        np.asarray([float(row["jump"]) for row in raw_rows]),
        np.asarray([float(row["dirconf"]) for row in raw_rows]),
        np.asarray([float(row["gtrans"]) for row in raw_rows]),
        source,
    )

    output: list[dict[str, Any]] = []
    for index, row in enumerate(raw_rows):
        condition_name = _condition_key(row)
        condition = manifest["conditions"][condition_name]
        episode_id = ":".join(
            (
                "task_heldout",
                split,
                row["_collection_id"],
                condition["condition_id"],
                row["suite"],
                row["task"],
                row["trial"],
            )
        )
        boundary_id = f"{episode_id}:{row['bound_idx']}"
        h = int(harmful[index] > 0.5)
        i = int(intentional[index] > 0.5)
        converted: dict[str, Any] = {
            **{name: float(row[name]) for name in FEATURES},
            "harmful": h,
            "intentional": i,
            "source": row["source"],
            "suite": row["suite"],
            "task": int(row["task"]),
            "trial": int(row["trial"]),
            "bound_idx": int(row["bound_idx"]),
            "condition": condition["condition_id"],
            "ep_success": int(float(row["ep_success"])),
            "ep_len": int(float(row["ep_len"])),
            "replan": int(float(row["replan"])),
            "obs_jitter": int(float(row["obs_jitter"])),
            "episode_id": episode_id,
            "boundary_id": boundary_id,
            "collection_id": row["_collection_id"],
        }
        converted["label_region"] = _label_region(converted, h, i)
        output.append(converted)
    return output, repair_counts


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _effective_rates(rows: list[dict[str, Any]]) -> dict[str, float]:
    by_episode = Counter(row["episode_id"] for row in rows)
    episodes_by_source = Counter(
        next(row["source"] for row in rows if row["episode_id"] == episode_id)
        for episode_id in by_episode
    )
    weights = np.asarray(
        [
            1.0
            / (
                len(episodes_by_source)
                * episodes_by_source[row["source"]]
                * by_episode[row["episode_id"]]
            )
            for row in rows
        ],
        dtype=np.float64,
    )
    return {
        "harmful": float(sum(weight * row["harmful"] for weight, row in zip(weights, rows))),
        "intentional": float(
            sum(weight * row["intentional"] for weight, row in zip(weights, rows))
        ),
    }


def _split_report(rows: list[dict[str, Any]], repair_counts: dict[str, int]) -> dict[str, Any]:
    episodes = {row["episode_id"] for row in rows}
    cells: dict[str, Any] = {}
    for suite, task, condition in sorted(
        {(row["suite"], row["task"], row["condition"]) for row in rows}
    ):
        selected = [
            row
            for row in rows
            if (row["suite"], row["task"], row["condition"])
            == (suite, task, condition)
        ]
        cells[f"{suite}:{task}:{condition}"] = {
            "episodes": len({row["episode_id"] for row in selected}),
            "boundaries": len(selected),
            "success_episodes": len(
                {
                    row["episode_id"]
                    for row in selected
                    if row["ep_success"] == 1
                }
            ),
            "harmful": sum(row["harmful"] for row in selected),
            "intentional": sum(row["intentional"] for row in selected),
        }
    return {
        "episodes": len(episodes),
        "boundaries": len(rows),
        "success_episodes": len(
            {row["episode_id"] for row in rows if row["ep_success"] == 1}
        ),
        "failed_episodes": len(
            {row["episode_id"] for row in rows if row["ep_success"] == 0}
        ),
        "harmful": sum(row["harmful"] for row in rows),
        "intentional": sum(row["intentional"] for row in rows),
        "raw_positive_rates": {
            "harmful": float(np.mean([row["harmful"] for row in rows])),
            "intentional": float(np.mean([row["intentional"] for row in rows])),
        },
        "source_episode_balanced_positive_rates": _effective_rates(rows),
        "collections": dict(sorted(Counter(row["collection_id"] for row in rows).items())),
        "label_regions": dict(sorted(Counter(row["label_region"] for row in rows).items())),
        "label_repair_counts": repair_counts,
        "cells": cells,
    }


def build(manifest_path: Path, output_root: Path | None = None) -> dict[str, Any]:
    manifest_path = manifest_path.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("manifest_id") != "btr_task_heldout_dataset":
        raise ValueError("Unexpected manifest ID")
    if manifest.get("status") != "frozen_before_build":
        raise ValueError("Dataset manifest is not frozen")
    for name, artifact in manifest["inputs"].items():
        path = _resolve(artifact["path"])
        if not path.is_file() or _sha256(path) != artifact["sha256"]:
            raise ValueError(f"Frozen input mismatch: {name}")

    root = (
        _resolve(manifest["outputs"]["root"])
        if output_root is None
        else output_root.expanduser().resolve()
    )
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing output: {root}")
    root.mkdir(parents=True, exist_ok=True)

    p1 = _load_p1(manifest)
    p3 = _load_p3(manifest)
    train_raw = _select_raw_rows(
        manifest, "train", list(manifest["partition"]["train_tasks"]), p1, p3
    )
    development_raw = _select_raw_rows(
        manifest,
        "development",
        list(manifest["partition"]["development_tasks"]),
        p1,
        p3,
    )
    train, train_repairs = _apply_labels(train_raw, "train", manifest)
    development, development_repairs = _apply_labels(
        development_raw, "development", manifest
    )

    acceptance = manifest["acceptance"]
    expected_cell_episodes = int(acceptance["episodes_per_suite_task_condition"])
    reports = {
        "train": _split_report(train, train_repairs),
        "development": _split_report(development, development_repairs),
    }
    if reports["train"]["episodes"] != int(acceptance["expected_train_episodes"]):
        raise ValueError("Train episode count mismatch")
    if reports["development"]["episodes"] != int(
        acceptance["expected_development_episodes"]
    ):
        raise ValueError("Development episode count mismatch")
    if any(
        cell["episodes"] != expected_cell_episodes
        for report in reports.values()
        for cell in report["cells"].values()
    ):
        raise ValueError("A suite/task/condition cell is not episode-balanced")

    train_tasks = {(row["suite"], row["task"]) for row in train}
    development_tasks = {(row["suite"], row["task"]) for row in development}
    overlap = train_tasks & development_tasks
    test_tasks = set(int(value) for value in manifest["partition"]["held_out_test_tasks"])
    leaked = [
        row["boundary_id"]
        for row in train + development
        if int(row["task"]) in test_tasks
    ]
    boundary_ids = [row["boundary_id"] for row in train + development]
    if overlap or leaked or len(boundary_ids) != len(set(boundary_ids)):
        raise ValueError(
            f"Leakage/identity audit failed: overlap={sorted(overlap)} "
            f"test_rows={len(leaked)} duplicate_boundaries={len(boundary_ids)-len(set(boundary_ids))}"
        )

    output_paths = {
        "train": root / manifest["outputs"]["train_csv"],
        "development": root / manifest["outputs"]["development_csv"],
    }
    _write_csv(output_paths["train"], train)
    _write_csv(output_paths["development"], development)
    audit = {
        "schema_version": 1,
        "valid": True,
        "manifest": str(manifest_path.relative_to(PROJECT_ROOT)),
        "manifest_sha256": _sha256(manifest_path),
        "builder": str(Path(__file__).resolve().relative_to(PROJECT_ROOT)),
        "builder_sha256": _sha256(Path(__file__).resolve()),
        "partition": manifest["partition"],
        "label_policy": manifest["label_policy"],
        "input_artifacts": manifest["inputs"],
        "reports": reports,
        "leakage_audit": {
            "train_development_task_overlap": [],
            "held_out_test_boundary_rows": 0,
            "duplicate_boundary_ids": 0,
            "train_task_keys": [list(key) for key in sorted(train_tasks)],
            "development_task_keys": [list(key) for key in sorted(development_tasks)],
        },
        "outputs": {
            split: {
                "path": str(path.relative_to(PROJECT_ROOT)),
                "sha256": _sha256(path),
                "rows": len(train if split == "train" else development),
                "episodes": reports[split]["episodes"],
            }
            for split, path in output_paths.items()
        },
    }
    audit_path = root / manifest["outputs"]["audit"]
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(json.dumps(audit, indent=2, sort_keys=True))
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-root", type=Path, default=None)
    args = parser.parse_args()
    build(args.manifest, args.output_root)


if __name__ == "__main__":
    main()
