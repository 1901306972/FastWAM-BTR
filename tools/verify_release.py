#!/usr/bin/env python3
"""Verify the frozen geometry-only BTR release without running simulation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/workshop_btr"
LIBERO_SUITES = ("libero_10", "libero_goal", "libero_object", "libero_spatial")
LIBERO_TASKS = (8, 9)
LIBERO_TRIALS = tuple(range(20))
ROBOTWIN_TASKS = ("open_microwave", "hanging_mug", "turn_switch")
EXTERNAL_ARTIFACT_PREFIXES = (
    "checkpoints/fastwam_release/libero_uncond_2cam224.pt",
    "checkpoints/fastwam_release/robotwin_uncond_3cam_384.pt",
    "checkpoints/DiffSynth-Studio/",
    "third_party/",
)

PAIR_FIELDS_LIBERO = (
    "seed",
    "env_seed",
    "renderer_offscreen_samples",
    "initial_state_hash",
    "initial_obs_hash",
    "plan0_raw_obs_hash",
    "plan0_model_obs_hash",
    "plan0_policy_image_hash",
    "plan0_policy_proprio_hash",
    "plan0_model_input_hash",
    "plan0_raw_chunk_hash",
    "replan",
    "obs_jitter",
)
PAIR_FIELDS_ROBOTWIN = (
    "accepted_env_seed",
    "evaluator_base_seed",
    "task_config",
    "instruction_type",
    "instruction",
    "instruction_sha256",
    "episode_info_sha256",
    "initial_observation_sha256",
    "replan_steps",
    "accepted_seed_manifest",
    "accepted_seed_manifest_sha256",
    "canonical_initial_observation_sha256",
)

RECEIPT_PAIRS = {
    "builder_sha256": "builder",
    "manifest_sha256": "manifest",
    "protocol_sha256": "protocol",
    "stress_eval_sha256": "stress_eval_path",
    "boundary_csv_sha256": "boundary_csv",
    "boundary_sha256": "boundary_csv",
    "trial_csv_sha256": "trial_csv",
    "trial_sha256": "trial_csv",
    "checkpoint_sha256": "checkpoint",
    "metrics_sha256": "metrics",
    "data_sha256": "data_csv",
    "development_data_sha256": "development_data_csv",
    "train_data_sha256": "train_data_csv",
    "dataset_audit_sha256": "dataset_audit",
    "training_metrics_sha256": "training_metrics",
    "provenance_sha256": "provenance",
}

LEGACY_RECEIPT_PATTERN = re.compile(r"(?:^|[._/-])v(?:\d+|3d)(?:$|[._/-])")
ALLOWED_HISTORICAL_RECEIPTS = (
    "experiments/libero/btr/manifests/workshop_btr_libero_source_boundaries.json",
)


class VerificationError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise VerificationError(message)


def read_json(relative: str | Path) -> Any:
    path = ROOT / relative
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def read_many(paths: Iterable[Path]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in sorted(paths):
        rows.extend(read_csv(path))
    return rows


def sha256(path: Path, cache: dict[Path, str] | None = None) -> str:
    resolved = path.resolve()
    if cache is not None and resolved in cache:
        return cache[resolved]
    digest = hashlib.sha256()
    with resolved.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    value = digest.hexdigest()
    if cache is not None:
        cache[resolved] = value
    return value


def exact_mcnemar(destroyed: int, rescued: int) -> float:
    discordant = destroyed + rescued
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, index) for index in range(min(destroyed, rescued) + 1))
    return min(1.0, 2.0 * tail / (2**discordant))


def as_int(row: dict[str, str], key: str) -> int:
    return int(float(row[key]))


def indexed(
    rows: list[dict[str, str]],
    fields: tuple[str, ...],
    *,
    expected_method: str | None = None,
) -> dict[tuple[Any, ...], dict[str, str]]:
    output: dict[tuple[Any, ...], dict[str, str]] = {}
    for row in rows:
        if expected_method is not None:
            require(row["method"] == expected_method, f"Unexpected method {row['method']!r}")
        key = tuple(int(row[field]) if field in {"task", "trial"} and row[field].isdigit() else row[field] for field in fields)
        require(key not in output, f"Duplicate row key: {key}")
        output[key] = row
    return output


def paired_cells(
    first: dict[tuple[Any, ...], dict[str, str]],
    second: dict[tuple[Any, ...], dict[str, str]],
) -> dict[str, Any]:
    require(set(first) == set(second), "Paired trial keys differ")
    ss = sf = fs = ff = 0
    for key in sorted(first):
        left = as_int(first[key], "success")
        right = as_int(second[key], "success")
        if left and right:
            ss += 1
        elif left:
            sf += 1
        elif right:
            fs += 1
        else:
            ff += 1
    return {
        "ss": ss,
        "sf": sf,
        "fs": fs,
        "ff": ff,
        "rescued": fs,
        "destroyed": sf,
        "net": fs - sf,
        "p": exact_mcnemar(sf, fs),
    }


def assert_pairing(
    first: dict[tuple[Any, ...], dict[str, str]],
    second: dict[tuple[Any, ...], dict[str, str]],
    fields: tuple[str, ...],
    label: str,
) -> None:
    require(set(first) == set(second), f"{label}: trial keys differ")
    for key in sorted(first):
        for field in fields:
            require(
                first[key].get(field) == second[key].get(field),
                f"{label}: {key} differs at {field}",
            )


def assert_rows_equal(
    observed: list[dict[str, str]], expected: list[dict[str, str]], label: str
) -> None:
    canonical = lambda row: tuple(sorted(row.items()))
    require(
        Counter(map(canonical, observed)) == Counter(map(canonical, expected)),
        f"{label}: derived rows differ from raw rows",
    )


def dataset_summary(path: Path) -> dict[str, Any]:
    rows = read_csv(path)
    required = {
        "jump",
        "jerk",
        "dirconf",
        "gtrans",
        "ijerk",
        "harmful",
        "intentional",
        "suite",
        "task",
        "condition",
        "episode_id",
        "boundary_id",
    }
    require(rows and required.issubset(rows[0]), f"Dataset schema mismatch: {path}")
    boundary_ids = [row["boundary_id"] for row in rows]
    require(len(boundary_ids) == len(set(boundary_ids)), f"Duplicate boundary IDs: {path}")
    for row in rows:
        condition = row["condition"]
        if condition == "clean_r10_o0":
            require((as_int(row, "replan"), as_int(row, "obs_jitter")) == (10, 0), f"Bad clean row: {path}")
        elif condition == "target_r5_o8":
            require((as_int(row, "replan"), as_int(row, "obs_jitter")) == (5, 8), f"Bad stress row: {path}")
        elif condition == "demo_randomized":
            require((as_int(row, "replan"), as_int(row, "obs_jitter")) == (24, 0), f"Bad RoboTwin row: {path}")
        else:
            raise VerificationError(f"Unexpected condition {condition!r}: {path}")
        require(all(math.isfinite(float(row[name])) for name in ("jump", "jerk", "dirconf", "gtrans", "ijerk")), f"Non-finite feature: {path}")
    return {
        "rows": len(rows),
        "episodes": len({row["episode_id"] for row in rows}),
        "harmful": sum(as_int(row, "harmful") for row in rows),
        "intentional": sum(as_int(row, "intentional") for row in rows),
        "tasks": sorted({row["task"] for row in rows}, key=lambda value: (not value.isdigit(), value)),
        "suites": sorted({row["suite"] for row in rows}),
        "conditions": sorted({row["condition"] for row in rows}),
    }


def verify_datasets() -> dict[str, Any]:
    libero_train_path = RESULTS / "libero_dataset/train_tasks_0_5.csv"
    libero_dev_path = RESULTS / "libero_dataset/development_tasks_6_7.csv"
    robotwin_train_path = RESULTS / "robotwin_training/dataset/train.csv"
    robotwin_dev_path = RESULTS / "robotwin_training/dataset/development.csv"
    summaries = {
        "libero_train": dataset_summary(libero_train_path),
        "libero_development": dataset_summary(libero_dev_path),
        "robotwin_train": dataset_summary(robotwin_train_path),
        "robotwin_development": dataset_summary(robotwin_dev_path),
    }
    expected_counts = {
        "libero_train": (7013, 288, 792, 1064),
        "libero_development": (2312, 96, 363, 319),
        "robotwin_train": (2506, 160, 693, 16),
        "robotwin_development": (1278, 40, 560, 20),
    }
    for name, expected in expected_counts.items():
        observed = summaries[name]
        require(
            tuple(observed[key] for key in ("rows", "episodes", "harmful", "intentional")) == expected,
            f"{name} counts differ: {observed}",
        )
    require(summaries["libero_train"]["tasks"] == [str(value) for value in range(6)], "LIBERO train task split differs")
    require(summaries["libero_development"]["tasks"] == ["6", "7"], "LIBERO Development task split differs")
    require(summaries["libero_train"]["suites"] == list(LIBERO_SUITES), "LIBERO train suites differ")
    require(summaries["libero_development"]["suites"] == list(LIBERO_SUITES), "LIBERO Development suites differ")

    robotwin_audit = read_json("results/workshop_btr/robotwin_training/dataset/dataset_audit.json")
    partition = robotwin_audit["partition"]
    expected_train_tasks = sorted(partition["train_anchor_tasks"] + partition["train_new_tasks"])
    require(summaries["robotwin_train"]["tasks"] == expected_train_tasks, "RoboTwin train task split differs")
    require(summaries["robotwin_development"]["tasks"] == sorted(partition["development_tasks"]), "RoboTwin Development task split differs")
    require(not set(ROBOTWIN_TASKS) & set(expected_train_tasks), "RoboTwin held-out task leaked into train")
    require(not set(ROBOTWIN_TASKS) & set(summaries["robotwin_development"]["tasks"]), "RoboTwin held-out task leaked into Development")

    libero_audit = read_json("results/workshop_btr/libero_dataset/dataset_audit.json")
    require(libero_audit["valid"] is True, "LIBERO dataset audit is not valid")
    require(robotwin_audit["valid"] is True, "RoboTwin dataset audit is not valid")
    return summaries


def libero_trial_rows(condition: str, method: str) -> list[dict[str, str]]:
    if method == "none":
        return read_csv(RESULTS / f"libero_baseline_controls/{condition}/per_trial.csv")
    if method == "naive_b5":
        root = RESULTS / f"libero_naive_evaluation/raw/{condition}"
        return read_many(root.glob("*/per_trial*.csv"))
    if method == "btr":
        root = RESULTS / f"libero_evaluation/raw/{condition}"
        paths = list(root.glob("*/per_trial*.csv"))
        if condition == "stress":
            paths.extend((RESULTS / "libero_evaluation/raw_shards/stress").glob("*/per_trial*.csv"))
        return read_many(paths)
    raise ValueError(method)


def libero_boundary_rows(condition: str, method: str) -> list[dict[str, str]]:
    if method == "none":
        return read_csv(RESULTS / f"libero_baseline_controls/{condition}/per_boundary.csv")
    if method == "naive_b5":
        return read_many((RESULTS / f"libero_naive_evaluation/raw/{condition}").glob("*/per_boundary*.csv"))
    if method == "btr":
        paths = list((RESULTS / f"libero_evaluation/raw/{condition}").glob("*/per_boundary*.csv"))
        if condition == "stress":
            paths.extend((RESULTS / "libero_evaluation/raw_shards/stress").glob("*/per_boundary*.csv"))
        return read_many(paths)
    raise ValueError(method)


def verify_libero_results() -> dict[str, Any]:
    expected_success = {
        "clean": {"none": 150, "naive_b5": 149, "btr": 155},
        "stress": {"none": 131, "naive_b5": 134, "btr": 140},
    }
    expected_cells = {
        "clean": {
            "none_naive_b5": (142, 8, 7, 3),
            "none_btr": (149, 1, 6, 4),
            "naive_b5_btr": (147, 2, 8, 3),
        },
        "stress": {
            "none_naive_b5": (118, 13, 16, 13),
            "none_btr": (127, 4, 13, 16),
            "naive_b5_btr": (126, 8, 14, 12),
        },
    }
    expected_boundaries = {
        "clean": {"none": (2822, 0, 0), "naive_b5": (2866, 2866, 160), "btr": (2678, 348, 97)},
        "stress": {"none": (7380, 0, 0), "naive_b5": (7411, 7411, 160), "btr": (6853, 2657, 160)},
    }
    report: dict[str, Any] = {"conditions": {}}
    all_tables: dict[str, dict[str, dict[tuple[Any, ...], dict[str, str]]]] = {}
    expected_keys = {(suite, task, trial) for suite in LIBERO_SUITES for task in LIBERO_TASKS for trial in LIBERO_TRIALS}
    for condition in ("clean", "stress"):
        tables: dict[str, dict[tuple[Any, ...], dict[str, str]]] = {}
        raw_rows: dict[str, list[dict[str, str]]] = {}
        for method in ("none", "naive_b5", "btr"):
            rows = libero_trial_rows(condition, method)
            raw_rows[method] = rows
            table = indexed(rows, ("suite", "task", "trial"), expected_method=method)
            require(set(table) == expected_keys, f"LIBERO {condition}/{method} cohort differs")
            require(sum(as_int(row, "success") for row in rows) == expected_success[condition][method], f"LIBERO {condition}/{method} success count differs")
            tables[method] = table
        assert_pairing(tables["none"], tables["naive_b5"], PAIR_FIELDS_LIBERO, f"LIBERO {condition} none/naive")
        assert_pairing(tables["none"], tables["btr"], PAIR_FIELDS_LIBERO, f"LIBERO {condition} none/BTR")
        comparisons: dict[str, Any] = {}
        for name, first, second in (
            ("none_naive_b5", "none", "naive_b5"),
            ("none_btr", "none", "btr"),
            ("naive_b5_btr", "naive_b5", "btr"),
        ):
            value = paired_cells(tables[first], tables[second])
            require(tuple(value[key] for key in ("ss", "sf", "fs", "ff")) == expected_cells[condition][name], f"LIBERO {condition}/{name} cells differ")
            comparisons[name] = value

        boundary_report: dict[str, Any] = {}
        for method in ("none", "naive_b5", "btr"):
            rows = libero_boundary_rows(condition, method)
            repairs = sum(as_int(row, "repaired") for row in rows)
            repaired_episodes = len({(row["suite"], row["task"], row["trial"]) for row in rows if as_int(row, "repaired")})
            require((len(rows), repairs, repaired_episodes) == expected_boundaries[condition][method], f"LIBERO {condition}/{method} boundary counts differ")
            if method == "naive_b5":
                require(all(as_int(row, "repaired") == 1 and float(row["repair_strength"]) == 1.0 for row in rows), f"LIBERO {condition} naive is not unconditional")
                require(all(not row["p_harmful"] and not row["p_intentional"] and not row["gate"] for row in rows), f"LIBERO {condition} naive contains BTR scores")
                by_episode: dict[tuple[str, str, str], list[int]] = defaultdict(list)
                for row in rows:
                    by_episode[(row["suite"], row["task"], row["trial"])].append(as_int(row, "bound_idx"))
                require(all(sorted(values) == list(range(len(values))) for values in by_episode.values()), f"LIBERO {condition} naive boundary indices are not contiguous")
            boundary_report[method] = {"rows": len(rows), "repairs": repairs, "episodes_repaired": repaired_episodes}

        primary_derived = read_csv(RESULTS / f"libero_evaluation/derived/{condition}/paired_per_trial.csv")
        threeway_derived = read_csv(RESULTS / f"libero_naive_evaluation/derived/{condition}/paired_per_trial.csv")
        assert_rows_equal(primary_derived, raw_rows["none"] + raw_rows["btr"], f"LIBERO {condition} primary paired CSV")
        assert_rows_equal(threeway_derived, raw_rows["none"] + raw_rows["naive_b5"] + raw_rows["btr"], f"LIBERO {condition} three-way paired CSV")
        report["conditions"][condition] = {
            "successes": expected_success[condition],
            "comparisons": comparisons,
            "boundaries": boundary_report,
        }
        all_tables[condition] = tables

    combined: dict[str, Any] = {}
    for name, first, second in (
        ("none_naive_b5", "none", "naive_b5"),
        ("none_btr", "none", "btr"),
        ("naive_b5_btr", "naive_b5", "btr"),
    ):
        first_rows = {(condition, *key): row for condition in ("clean", "stress") for key, row in all_tables[condition][first].items()}
        second_rows = {(condition, *key): row for condition in ("clean", "stress") for key, row in all_tables[condition][second].items()}
        combined[name] = paired_cells(first_rows, second_rows)
    require(tuple(combined["none_btr"][key] for key in ("ss", "sf", "fs", "ff")) == (276, 5, 19, 20), "LIBERO combined none/BTR cells differ")
    require(tuple(combined["none_naive_b5"][key] for key in ("ss", "sf", "fs", "ff")) == (260, 21, 23, 16), "LIBERO combined none/naive cells differ")
    require(tuple(combined["naive_b5_btr"][key] for key in ("ss", "sf", "fs", "ff")) == (273, 10, 22, 15), "LIBERO combined naive/BTR cells differ")
    summary = read_json("results/workshop_btr/libero_evaluation/derived/comparison_summary.json")
    require(summary["combined"]["none"]["successes"] == 281, "LIBERO summary baseline differs")
    require(summary["combined"]["btr"]["successes"] == 295, "LIBERO summary BTR differs")
    require(abs(summary["combined_paired"]["exact_mcnemar_pvalue"] - combined["none_btr"]["p"]) < 1e-15, "LIBERO summary McNemar differs")
    naive_summary = read_json("results/workshop_btr/libero_naive_evaluation/derived/comparison_summary.json")
    require(naive_summary["combined"]["success"]["naive_b5"]["successes"] == 283, "LIBERO naive summary differs")
    report["combined"] = {
        "successes": {"none": 281, "naive_b5": 283, "btr": 295},
        "comparisons": combined,
    }
    return report


def verify_robotwin_results() -> dict[str, Any]:
    base_root = RESULTS / "robotwin_evaluation"
    baseline_rows = read_many((base_root / "baseline/none").glob("*/per_trial.csv"))
    btr_rows = read_many((base_root / "evaluation").glob("*/per_trial.csv"))
    baseline = indexed(baseline_rows, ("task", "trial"), expected_method="none")
    btr = indexed(btr_rows, ("task", "trial"), expected_method="btr")
    expected_keys = {(task, trial) for task in ROBOTWIN_TASKS for trial in range(20)}
    require(set(baseline) == expected_keys and set(btr) == expected_keys, "RoboTwin held-out cohort differs")
    assert_pairing(baseline, btr, PAIR_FIELDS_ROBOTWIN, "RoboTwin none/BTR")
    require(all(row["task_config"] == "demo_randomized" and as_int(row, "replan_steps") == 24 for row in baseline_rows + btr_rows), "RoboTwin runtime protocol differs")
    require(all(float(row["btr_gate_threshold"]) == 0.55 for row in btr_rows), "RoboTwin gate threshold differs")
    cells = paired_cells(baseline, btr)
    require(tuple(cells[key] for key in ("ss", "sf", "fs", "ff")) == (25, 5, 8, 22), "RoboTwin paired cells differ")
    require(sum(as_int(row, "success") for row in baseline_rows) == 30, "RoboTwin baseline count differs")
    require(sum(as_int(row, "success") for row in btr_rows) == 33, "RoboTwin BTR count differs")
    expected_per_task = {"open_microwave": (8, 10), "hanging_mug": (9, 10), "turn_switch": (13, 13)}
    per_task: dict[str, Any] = {}
    for task, expected in expected_per_task.items():
        observed = (
            sum(as_int(row, "success") for key, row in baseline.items() if key[0] == task),
            sum(as_int(row, "success") for key, row in btr.items() if key[0] == task),
        )
        require(observed == expected, f"RoboTwin {task} success count differs")
        per_task[task] = {"none": observed[0], "btr": observed[1]}

    baseline_boundaries = read_many((base_root / "baseline/none").glob("*/per_boundary.csv"))
    btr_boundaries = read_many((base_root / "evaluation").glob("*/per_boundary.csv"))
    repairs = sum(as_int(row, "repaired") for row in btr_boundaries)
    repaired_trials = len({(row["task"], row["trial"]) for row in btr_boundaries if as_int(row, "repaired")})
    require((len(baseline_boundaries), len(btr_boundaries), repairs, repaired_trials) == (3250, 3118, 999, 60), "RoboTwin boundary counts differ")
    require(sum(as_int(row, "repaired") for row in baseline_boundaries) == 0, "RoboTwin baseline repairs actions")
    paired_rows = read_csv(base_root / "evaluation/analysis/paired_trials.csv")
    require(len(paired_rows) == 60, "RoboTwin paired analysis row count differs")
    for row in paired_rows:
        key = (row["task"], int(row["trial"]))
        require(as_int(row, "baseline_success") == as_int(baseline[key], "success"), f"RoboTwin paired baseline row differs: {key}")
        require(as_int(row, "btr_success") == as_int(btr[key], "success"), f"RoboTwin paired BTR row differs: {key}")
    summary = read_json("results/workshop_btr/robotwin_evaluation/evaluation/analysis/analysis_summary.json")
    require(summary["overall"]["baseline_success"] == 30 and summary["overall"]["btr_success"] == 33, "RoboTwin summary counts differ")
    require(abs(summary["overall"]["exact_mcnemar_pvalue"] - cells["p"]) < 1e-15, "RoboTwin summary McNemar differs")

    selection = read_json("results/workshop_btr/robotwin_evaluation/training/deployment_selection.json")
    require(selection["selected"]["seed"] == 23, "RoboTwin selected seed differs")
    require(selection["selected"]["selected_gate_threshold"] == 0.55, "RoboTwin selected threshold differs")
    command = [sys.executable, str(ROOT / "experiments/robotwin/btr_domain/select_deployment.py"), "--check-existing"]
    checked = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=False)
    require(checked.returncode == 0, f"RoboTwin selection recomputation failed: {checked.stderr.strip()}")
    return {
        "successes": {"none": 30, "btr": 33},
        "cells": cells,
        "per_task": per_task,
        "boundaries": {"none": len(baseline_boundaries), "btr": len(btr_boundaries), "repairs": repairs},
        "selection": {"seed": 23, "threshold": 0.55},
    }


def resolve_receipt_path(value: str) -> Path:
    path = Path(value)
    require(not path.is_absolute(), f"Absolute artifact path is not portable: {value}")
    resolved = (ROOT / path).resolve()
    require(resolved == ROOT or ROOT in resolved.parents, f"Artifact escapes project root: {value}")
    return resolved


def verify_receipts(full_hash: bool) -> dict[str, Any]:
    json_files = sorted((ROOT / "experiments").rglob("*.json")) + sorted((ROOT / "results/workshop_btr").rglob("*.json")) + [ROOT / "RELEASE_MANIFEST.json"]
    cache: dict[Path, str] = {}
    hash_index: dict[str, Path] | None = None
    checked = skipped_large = historical = external = 0

    def repository_hash_index() -> dict[str, Path]:
        nonlocal hash_index
        if hash_index is None:
            hash_index = {}
            for candidate in ROOT.rglob("*"):
                if not candidate.is_file() or ".git" in candidate.parts:
                    continue
                hash_index.setdefault(sha256(candidate, cache), candidate)
        return hash_index

    def check_candidate(owner: Path, item: dict[str, Any], path_key: str, hash_key: str, size_key: str | None) -> None:
        nonlocal checked, skipped_large, historical, external
        value = item[path_key]
        target = resolve_receipt_path(value)
        if not target.is_file():
            if value.startswith(EXTERNAL_ARTIFACT_PREFIXES):
                external += 1
                return
            relocated = repository_hash_index().get(item[hash_key])
            if relocated is not None:
                checked += 1
                return
            allowed = bool(LEGACY_RECEIPT_PATTERN.search(value)) or (
                owner == RESULTS / "libero_source_boundaries/dataset_audit.json"
                and value.startswith(ALLOWED_HISTORICAL_RECEIPTS)
            )
            require(allowed, f"Missing artifact receipt target: {owner.relative_to(ROOT)} -> {value}")
            historical += 1
            return
        if size_key is not None and size_key in item:
            require(int(item[size_key]) == target.stat().st_size, f"Artifact size mismatch: {value}")
        if target.stat().st_size > 100 * 1024 * 1024 and not full_hash:
            skipped_large += 1
            return
        require(sha256(target, cache) == item[hash_key], f"Artifact hash mismatch: {value}")
        checked += 1

    def visit(owner: Path, value: Any) -> None:
        if isinstance(value, dict):
            candidates: list[tuple[str, str, str | None]] = []
            if isinstance(value.get("path"), str) and isinstance(value.get("sha256"), str):
                candidates.append(("path", "sha256", "size"))
            for hash_key, path_key in RECEIPT_PAIRS.items():
                if isinstance(value.get(hash_key), str) and isinstance(value.get(path_key), str):
                    candidates.append((path_key, hash_key, None))
            for path_key, hash_key, size_key in candidates:
                check_candidate(owner, value, path_key, hash_key, size_key)
            for child in value.values():
                visit(owner, child)
        elif isinstance(value, list):
            for child in value:
                visit(owner, child)

    for path in json_files:
        require(path.is_file(), f"Missing JSON artifact: {path.relative_to(ROOT)}")
        visit(path, json.loads(path.read_text(encoding="utf-8")))
    return {
        "hashes_checked": checked,
        "large_hashes_skipped": skipped_large,
        "external_artifacts_not_installed": external,
        "historical_receipts_not_required": historical,
    }


def verify_model_invariants() -> dict[str, Any]:
    sys.path.insert(0, str(ROOT / "src"))
    import torch.nn as nn
    from fastwam.btr_net import BTR_FEATURE_NAMES, BTRNet, load_btr_net

    require(BTR_FEATURE_NAMES == ("jump", "jerk", "dirconf", "gtrans", "ijerk"), "BTR feature order differs")
    net = BTRNet()
    linear = [module for module in net.modules() if isinstance(module, nn.Linear)]
    require([(module.in_features, module.out_features) for module in linear] == [(5, 128), (128, 128), (128, 128), (128, 2)], "BTR architecture differs")
    require(net.num_params == 34050 and net.dropout == 0.1 and net.blend_steps == 5, "BTR constants differ")
    checkpoints = {
        "libero": RESULTS / "libero_training/coherent_source_episode/seed_37/btr.pt",
        "robotwin": RESULTS / "robotwin_training/training/task_episode_balanced/seed_23/btr.pt",
    }
    for name, path in checkpoints.items():
        loaded = load_btr_net(path, map_location="cpu")
        require(loaded.num_params == 34050, f"{name} BTR checkpoint architecture differs")
        require(tuple(loaded.feat_mean.shape) == (5,) and tuple(loaded.feat_std.shape) == (5,), f"{name} normalization shape differs")
        require(bool((loaded.feat_std > 0).all()), f"{name} normalization is invalid")
    return {"features": list(BTR_FEATURE_NAMES), "architecture": [5, 128, 128, 128, 2], "parameters": 34050}


def verify_portability() -> dict[str, Any]:
    forbidden = (
        "/data/" + "wengang/",
        "FastWAM_BTR_" + "RoboTwin_Targeted",
        "deployment_aligned_" + "semantic",
    )
    roots = [ROOT / name for name in ("README.md", "EXPERIMENT_SETUP.md", "experiments", "results", "src", "configs")]
    scanned = 0
    for base in roots:
        paths = [base] if base.is_file() else base.rglob("*")
        for path in paths:
            if not path.is_file() or path.suffix.lower() not in {".py", ".json", ".yaml", ".yml", ".md", ".toml", ".txt", ".csv"}:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for token in forbidden:
                require(token not in text, f"Non-portable or excluded reference {token!r}: {path.relative_to(ROOT)}")
            scanned += 1
    archive_map = "ARCHIVE_PATH_" + "MAP.json"
    require(not (ROOT / archive_map).exists(), f"{archive_map} must not exist")
    require(not any(path.is_symlink() and not path.exists() for path in ROOT.rglob("*")), "Broken symlink exists")
    return {"text_files_scanned": scanned}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-hash", action="store_true", help="Hash the two 12 GB Fast-WAM checkpoints as well")
    args = parser.parse_args()
    release = read_json("RELEASE_MANIFEST.json")
    require(release.get("format") == "fastwam.geometry-btr-task-heldout-release", "Unexpected release manifest format")
    result = {
        "valid": True,
        "full_hash": args.full_hash,
        "model": verify_model_invariants(),
        "datasets": verify_datasets(),
        "libero": verify_libero_results(),
        "robotwin": verify_robotwin_results(),
        "receipts": verify_receipts(args.full_hash),
        "portability": verify_portability(),
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except VerificationError as error:
        print(f"VERIFICATION FAILED: {error}", file=sys.stderr)
        raise SystemExit(1)
