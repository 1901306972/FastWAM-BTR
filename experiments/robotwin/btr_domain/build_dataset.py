#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.libero.btr.build_boundary_dataset import (  # noqa: E402
    FEATURE_COLUMNS,
    apply_label_repair,
)


DEFAULT_PROTOCOL = Path(__file__).with_name("training_protocol.json")
OUTPUT_COLUMNS = (
    *FEATURE_COLUMNS,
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


def _resolve(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No rows in {path}")
    return rows


def _task_rows(
    root: Path,
    task: str,
    *,
    split: str,
    collection_id: str,
    feature_space: str,
    expected_episodes: int | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    trial_path = root / task / "per_trial.csv"
    boundary_path = root / task / "per_boundary.csv"
    trials = _read_csv(trial_path)
    boundaries = _read_csv(boundary_path)
    if expected_episodes is not None and len(trials) != expected_episodes:
        raise ValueError(f"{task} has {len(trials)} trials, expected {expected_episodes}")
    if any(row.get("task") != task for row in trials + boundaries):
        raise ValueError(f"Task identity mismatch in {task}")
    if any(row.get("method") != "none" for row in trials + boundaries):
        raise ValueError(f"Non-baseline row found in {task}")
    if any(row.get("task_config") != "demo_randomized" for row in trials + boundaries):
        raise ValueError(f"Unexpected task_config in {task}")
    if any(row.get("btr_feature_space") != feature_space for row in trials):
        raise ValueError(f"Unexpected feature space in {task} trials")
    if any(row.get("feature_space") != feature_space for row in boundaries):
        raise ValueError(f"Unexpected feature space in {task} boundaries")

    trial_by_id = {int(row["trial"]): row for row in trials}
    if len(trial_by_id) != len(trials):
        raise ValueError(f"Duplicate trial IDs in {task}")

    rows: list[dict[str, Any]] = []
    for boundary in boundaries:
        trial_id = int(boundary["trial"])
        trial = trial_by_id[trial_id]
        success = int(trial["success"])
        accepted_seed = int(trial["accepted_env_seed"])
        boundary_index = int(boundary["boundary_index"])
        arm = str(boundary["arm"])
        features = {name: float(boundary[name]) for name in FEATURE_COLUMNS}
        if not np.isfinite(np.asarray(list(features.values()), dtype=np.float64)).all():
            raise ValueError(f"Non-finite feature in {task} trial={trial_id}")
        episode_id = f"robotwin:{split}:{task}:seed{accepted_seed}:trial{trial_id}"
        rows.append(
            {
                **features,
                "harmful": 1 if success == 0 else 0,
                "intentional": 0,
                "source": f"robotwin_random:{task}",
                "suite": "robotwin",
                "task": task,
                "trial": trial_id,
                "bound_idx": f"{boundary_index}:{arm}",
                "condition": "demo_randomized",
                "ep_success": success,
                "ep_len": int(trial["episode_length"]),
                "replan": int(trial["replan_steps"]),
                "obs_jitter": int(trial["observation_jitter_pixels"]),
                "episode_id": episode_id,
                "boundary_id": f"{episode_id}:boundary{boundary_index}:{arm}",
                "label_region": "unrepaired",
                "collection_id": collection_id,
            }
        )
    return rows, {
        "task": task,
        "trial_csv": _relative(trial_path),
        "trial_csv_sha256": _sha256(trial_path),
        "boundary_csv": _relative(boundary_path),
        "boundary_csv_sha256": _sha256(boundary_path),
        "episodes": len(trials),
        "boundaries": len(rows),
        "successes": sum(int(row["success"]) for row in trials),
    }


def _apply_labels(rows: list[dict[str, Any]]) -> dict[str, int]:
    harmful = np.asarray([row["harmful"] for row in rows], dtype=np.float32)
    intentional = np.asarray([row["intentional"] for row in rows], dtype=np.float32)
    jump = np.asarray([row["jump"] for row in rows], dtype=np.float32)
    dirconf = np.asarray([row["dirconf"] for row in rows], dtype=np.float32)
    gtrans = np.asarray([row["gtrans"] for row in rows], dtype=np.float32)
    repair_source = np.full(len(rows), "stress_outcome", dtype=object)
    harmful, intentional, counts = apply_label_repair(
        harmful=harmful,
        intentional=intentional,
        jump=jump,
        dirconf=dirconf,
        gtrans=gtrans,
        source=repair_source,
    )
    for index, row in enumerate(rows):
        row["harmful"] = int(harmful[index])
        row["intentional"] = int(intentional[index])
        if row["intentional"] == 1:
            row["label_region"] = "intentional"
        elif row["harmful"] == 1:
            row["label_region"] = "harmful"
        else:
            row["label_region"] = "benign"
    return counts


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(OUTPUT_COLUMNS))
        writer.writeheader()
        writer.writerows({name: row[name] for name in OUTPUT_COLUMNS} for row in rows)


def _effective_positive_rates(rows: list[dict[str, Any]]) -> dict[str, float]:
    by_task_episode: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        by_task_episode[str(row["task"])][str(row["episode_id"])].append(row)
    result: dict[str, float] = {}
    for label in ("harmful", "intentional"):
        task_rates = []
        for episodes in by_task_episode.values():
            episode_rates = [
                float(np.mean([row[label] for row in episode_rows]))
                for episode_rows in episodes.values()
            ]
            task_rates.append(float(np.mean(episode_rates)))
        result[label] = float(np.mean(task_rates))
    return result


def _report(rows: list[dict[str, Any]], repairs: dict[str, int]) -> dict[str, Any]:
    episodes = {str(row["episode_id"]) for row in rows}
    tasks = sorted({str(row["task"]) for row in rows})
    return {
        "tasks": tasks,
        "episodes": len(episodes),
        "boundaries": len(rows),
        "success_episodes": len(
            {str(row["episode_id"]) for row in rows if int(row["ep_success"]) == 1}
        ),
        "failed_episodes": len(
            {str(row["episode_id"]) for row in rows if int(row["ep_success"]) == 0}
        ),
        "harmful": int(sum(int(row["harmful"]) for row in rows)),
        "intentional": int(sum(int(row["intentional"]) for row in rows)),
        "raw_row_positive_rates": {
            "harmful": float(np.mean([row["harmful"] for row in rows])),
            "intentional": float(np.mean([row["intentional"] for row in rows])),
        },
        "task_episode_balanced_positive_rates": _effective_positive_rates(rows),
        "episodes_per_task": dict(sorted(Counter(row["task"] for row in {row["episode_id"]: row for row in rows}.values()).items())),
        "boundaries_per_task": dict(sorted(Counter(row["task"] for row in rows).items())),
        "label_regions": dict(sorted(Counter(row["label_region"] for row in rows).items())),
        "label_repair_counts": repairs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    args = parser.parse_args()
    protocol_path = args.protocol.resolve()
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("protocol_id") != "robotwin_btr_training":
        raise ValueError("Unexpected protocol ID")

    artifacts = protocol["artifacts"]
    collection_raw = _resolve(artifacts["collection_root"]) / "raw"
    anchor_root = _resolve(artifacts["train_anchor_root"])
    output_root = _resolve(artifacts["dataset_root"])
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"Refusing to overwrite dataset output: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)

    feature_space = str(protocol["feature_space"])
    expected = int(protocol["episodes_per_new_collection_task"])
    partition = protocol["partition"]
    train_rows: list[dict[str, Any]] = []
    development_rows: list[dict[str, Any]] = []
    inputs: list[dict[str, Any]] = []

    for task in partition["train_new_tasks"]:
        rows, record = _task_rows(
            collection_raw,
            task,
            split="train",
            collection_id="robotwin_training_collection",
            feature_space=feature_space,
            expected_episodes=expected,
        )
        train_rows.extend(rows)
        inputs.append({"split": "train", "kind": "new", **record})
    for task in partition["train_anchor_tasks"]:
        rows, record = _task_rows(
            anchor_root,
            task,
            split="train",
            collection_id="robotwin_tcp_anchor_20260726",
            feature_space=feature_space,
            expected_episodes=20,
        )
        train_rows.extend(rows)
        inputs.append({"split": "train", "kind": "anchor", **record})
    for task in partition["development_tasks"]:
        rows, record = _task_rows(
            collection_raw,
            task,
            split="development",
            collection_id="robotwin_training_collection",
            feature_space=feature_space,
            expected_episodes=expected,
        )
        development_rows.extend(rows)
        inputs.append({"split": "development", "kind": "new", **record})

    train_repairs = _apply_labels(train_rows)
    development_repairs = _apply_labels(development_rows)
    train_tasks = {str(row["task"]) for row in train_rows}
    development_tasks = {str(row["task"]) for row in development_rows}
    test_tasks = set(partition["held_out_test_tasks"])
    overlap = train_tasks & development_tasks
    leaked = (train_tasks | development_tasks) & test_tasks
    boundary_ids = [row["boundary_id"] for row in train_rows + development_rows]
    if overlap or leaked or len(boundary_ids) != len(set(boundary_ids)):
        raise ValueError(
            f"Leakage audit failed overlap={sorted(overlap)} leaked={sorted(leaked)} "
            f"duplicate_boundaries={len(boundary_ids) - len(set(boundary_ids))}"
        )

    train_path = output_root / "train.csv"
    development_path = output_root / "development.csv"
    _write_csv(train_path, train_rows)
    _write_csv(development_path, development_rows)
    audit = {
        "schema_version": 1,
        "valid": True,
        "protocol": _relative(protocol_path),
        "protocol_sha256": _sha256(protocol_path),
        "builder": _relative(Path(__file__)),
        "builder_sha256": _sha256(Path(__file__).resolve()),
        "feature_space": feature_space,
        "partition": partition,
        "label_policy": protocol["label_policy"],
        "inputs": inputs,
        "reports": {
            "train": _report(train_rows, train_repairs),
            "development": _report(development_rows, development_repairs),
        },
        "leakage_audit": {
            "train_development_task_overlap": [],
            "held_out_test_tasks_present": [],
            "duplicate_boundary_ids": 0,
        },
        "outputs": {
            "train": {"path": _relative(train_path), "sha256": _sha256(train_path)},
            "development": {
                "path": _relative(development_path),
                "sha256": _sha256(development_path),
            },
        },
    }
    audit_path = output_root / "dataset_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(audit["reports"], indent=2, sort_keys=True))
    print(f"Dataset audit: {audit_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
