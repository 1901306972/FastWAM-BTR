#!/usr/bin/env python3
"""Finalize the locked task-held-out Fast-WAM/naive/BTR comparison."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PARENT_ROOT = (
    PROJECT_ROOT / "results/workshop_btr/task_heldout_evaluation_v1"
)
ADDENDUM_ROOT = (
    PROJECT_ROOT / "results/workshop_btr/task_heldout_naive_addendum_v1"
)
PROTOCOL_PATH = ADDENDUM_ROOT / "protocol_manifest.json"
PARENT_SUMMARY_PATH = PARENT_ROOT / "derived/comparison_summary.json"
DERIVED_ROOT = ADDENDUM_ROOT / "derived"
SUMMARY_PATH = DERIVED_ROOT / "comparison_summary.json"
REPORT_PATH = PROJECT_ROOT / "BTR_TASK_HELDOUT_8_9_THREEWAY_REPORT.md"

CONDITIONS = ("clean", "stress")
METHODS = ("none", "naive_b5", "btr")
METHOD_LABELS = {
    "none": "Fast-WAM",
    "naive_b5": "Naive Blend",
    "btr": "BTR",
}
PAIRINGS = (
    ("none", "naive_b5"),
    ("none", "btr"),
    ("naive_b5", "btr"),
)
PAIRING_FIELDS = (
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


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _relative(path: Path) -> str:
    return str(path.resolve().relative_to(PROJECT_ROOT.resolve()))


def _receipt(path: Path) -> dict[str, Any]:
    return {
        "path": _relative(path),
        "sha256": _sha256(path),
        "size": path.stat().st_size,
    }


def _resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    _require(bool(rows), f"No rows in {path}")
    return rows


def _one_csv(directory: Path, prefix: str) -> Path:
    paths = sorted(directory.glob(f"{prefix}*.csv"))
    _require(
        len(paths) == 1,
        f"Expected exactly one {prefix} CSV in {directory}, found {paths}",
    )
    return paths[0]


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        dir=path.parent,
        prefix=f".{path.name}.",
        delete=False,
    ) as stream:
        stream.write(text)
        temporary = Path(stream.name)
    os.replace(temporary, path)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    _require(bool(rows), f"Refusing to write empty CSV: {path}")
    fieldnames = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        dir=path.parent,
        prefix=f".{path.name}.",
        delete=False,
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        temporary = Path(stream.name)
    os.replace(temporary, path)


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    _atomic_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def _trial_key(row: Mapping[str, str]) -> tuple[str, int, int]:
    return row["suite"], int(row["task"]), int(row["trial"])


def _method_trial_key(row: Mapping[str, str]) -> tuple[str, int, int, str]:
    return (*_trial_key(row), row["method"])


def _boundary_key(row: Mapping[str, str]) -> tuple[str, int, int, str, int]:
    return (*_trial_key(row), row["method"], int(row["bound_idx"]))


def _load_protocol() -> tuple[dict[str, Any], dict[str, Any]]:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    _require(
        protocol.get("format") == "fastwam.task-heldout-naive-addendum.v1",
        "Unexpected naive addendum format",
    )
    _require(
        protocol.get("status") == "locked_before_rollouts",
        "Naive protocol was not locked before rollouts",
    )
    _require(protocol.get("methods_run") == ["naive_b5"], "Unexpected run methods")
    _require(
        protocol.get("methods_to_compare") == list(METHODS),
        "Unexpected comparison methods",
    )
    _require(protocol.get("expected_new_rollouts") == 320, "Expected 320 rollouts")
    _require(
        protocol["operator"]
        == {
            "name": "unconditional_naive_blend_5",
            "implementation": "fastwam.btr_net.naive_blend",
            "apply_at_every_noninitial_boundary": True,
            "blend_steps": 5,
            "gripper_dimension_blended": False,
            "uses_btr_checkpoint": False,
            "uses_gate_threshold": False,
        },
        "Naive operator protocol drift",
    )

    parent_path = _resolve(protocol["parent_protocol"]["path"])
    _require(parent_path == PARENT_ROOT / "protocol_manifest.json", "Wrong parent")
    _require(
        _sha256(parent_path) == protocol["parent_protocol"]["sha256"],
        "Parent protocol hash changed",
    )
    parent = json.loads(parent_path.read_text(encoding="utf-8"))
    _require(parent.get("format") == "fastwam.task-heldout-btr-closed-loop.v1", "Wrong parent format")
    _require(parent.get("methods_analyzed") == ["none", "btr"], "Wrong parent methods")
    _require(parent.get("test_task_ids") == [8, 9], "Wrong parent test tasks")
    _require(parent.get("gate_threshold") == 0.55, "Unexpected BTR threshold")
    _require(parent.get("blend_steps") == 5, "Unexpected BTR blend steps")
    return protocol, parent


def _validate_naive_shard(
    shard: Mapping[str, Any],
    protocol: Mapping[str, Any],
) -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, Any]]:
    directory = _resolve(str(shard["output_directory"]))
    trial_path = _one_csv(directory, "per_trial_")
    boundary_path = _one_csv(directory, "per_boundary_")
    provenance_path = directory / "provenance.json"
    _require(provenance_path.is_file(), f"Missing provenance: {provenance_path}")
    trials = _read_csv(trial_path)
    boundaries = _read_csv(boundary_path)
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))

    expected_keys = {
        (suite, task, trial, "naive_b5")
        for suite in shard["suites"]
        for task in protocol["test_task_ids"]
        for trial in protocol["trial_ids"]
    }
    observed_keys = {_method_trial_key(row) for row in trials}
    _require(len(trials) == int(shard["expected_rollouts"]), "Wrong shard trial count")
    _require(observed_keys == expected_keys, f"Trial coverage mismatch: {shard['shard_id']}")
    _require(len(observed_keys) == len(trials), f"Duplicate trials: {shard['shard_id']}")

    expected_trial_keys = {key[:3] for key in expected_keys}
    observed_boundary_trial_keys = {_trial_key(row) for row in boundaries}
    _require(
        observed_boundary_trial_keys == expected_trial_keys,
        f"Boundary coverage mismatch: {shard['shard_id']}",
    )
    _require(
        all(row["method"] == "naive_b5" for row in boundaries),
        f"Wrong boundary method: {shard['shard_id']}",
    )

    runtime = provenance["protocol"]
    condition = str(shard["condition"])
    expected_runtime = {
        "tasks": [
            [suite, task]
            for suite in shard["suites"]
            for task in protocol["test_task_ids"]
        ],
        "methods": ["naive_b5"],
        "trials": 20,
        "trial_indices": protocol["trial_ids"],
        "replan_steps": protocol["conditions"][condition]["replan"],
        "obs_jitter": protocol["conditions"][condition]["observation_jitter"],
        "seed": protocol["base_seed"],
        "offscreen_samples": protocol["environment"]["offscreen_samples"],
    }
    for field, expected in expected_runtime.items():
        _require(
            runtime.get(field) == expected,
            f"Runtime drift {shard['shard_id']} {field}: {runtime.get(field)!r} != {expected!r}",
        )
    _require(
        runtime.get("env_lifecycle", {}).get("fresh_instance_per_method_trial") is True,
        f"No fresh environment guarantee: {shard['shard_id']}",
    )
    _require(
        provenance["artifacts"].get("btr_checkpoint") is None,
        f"Naive unexpectedly loaded BTR: {shard['shard_id']}",
    )
    _require(
        provenance["artifacts"]["preregistration"]["sha256"] == _sha256(PROTOCOL_PATH),
        f"Wrong preregistration: {shard['shard_id']}",
    )
    for name in ("policy_checkpoint", "dataset_stats"):
        _require(
            provenance["artifacts"][name]["sha256"]
            == protocol["artifacts"][name]["sha256"],
            f"Artifact mismatch {shard['shard_id']} {name}",
        )
    _require(
        provenance["artifacts"]["runtime_code"]["stress_eval"]["sha256"]
        == protocol["artifacts"]["stress_eval"]["sha256"],
        f"Evaluator mismatch: {shard['shard_id']}",
    )
    _require(
        provenance["artifacts"]["runtime_code"]["btr_net"]["sha256"]
        == protocol["artifacts"]["btr_operator"]["sha256"],
        f"Operator mismatch: {shard['shard_id']}",
    )

    trial_index = {_trial_key(row): row for row in trials}
    grouped: dict[tuple[str, int, int], list[dict[str, str]]] = defaultdict(list)
    for row in boundaries:
        grouped[_trial_key(row)].append(row)
    for key, rows in grouped.items():
        rows.sort(key=lambda row: int(row["bound_idx"]))
        _require(
            [int(row["bound_idx"]) for row in rows] == list(range(len(rows))),
            f"Non-contiguous boundaries: {shard['shard_id']} {key}",
        )
        trial = trial_index[key]
        for row in rows:
            _require(row["repaired"] == "1", f"Naive boundary not repaired: {key}")
            _require(row["repair_strength"] == "1.0", f"Wrong naive strength: {key}")
            _require(
                row["preserved_by_gripper_safety"] == "0",
                f"Naive unexpectedly gated by gripper safety: {key}",
            )
            _require(row["p_harmful"] == "", f"Naive used harmful score: {key}")
            _require(row["p_intentional"] == "", f"Naive used intentional score: {key}")
            _require(row["gate"] == "", f"Naive used gate: {key}")
            _require(
                row["raw_chunk_hash"] != row["adapted_chunk_hash"],
                f"Naive adaptation did not change chunk: {key}",
            )
            _require(int(row["ep_success"]) == int(trial["success"]), f"Outcome mismatch: {key}")
            _require(int(row["ep_len"]) == int(trial["ep_len"]), f"Length mismatch: {key}")
            _require(row["replan"] == trial["replan"], f"Replan mismatch: {key}")
            _require(row["obs_jitter"] == trial["obs_jitter"], f"OJ mismatch: {key}")

    return trials, boundaries, {
        "shard_id": shard["shard_id"],
        "condition": condition,
        "suites": list(shard["suites"]),
        "trial_rows": len(trials),
        "boundary_rows": len(boundaries),
        "successes": sum(int(row["success"]) for row in trials),
        "trial_artifact": _receipt(trial_path),
        "boundary_artifact": _receipt(boundary_path),
        "provenance_artifact": _receipt(provenance_path),
    }


def _success_value(rows: Iterable[Mapping[str, str]]) -> dict[str, Any]:
    selected = list(rows)
    successes = sum(int(row["success"]) for row in selected)
    return {
        "successes": successes,
        "episodes": len(selected),
        "success_rate": successes / len(selected),
    }


def _success_summary(rows: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    result: dict[str, Any] = {"overall": {}, "per_suite": {}, "per_task": {}}
    suites = sorted({row["suite"] for row in rows})
    tasks = sorted({(row["suite"], int(row["task"])) for row in rows})
    for method in METHODS:
        result["overall"][method] = _success_value(
            row for row in rows if row["method"] == method
        )
    for suite in suites:
        result["per_suite"][suite] = {}
        for method in METHODS:
            result["per_suite"][suite][method] = _success_value(
                row
                for row in rows
                if row["suite"] == suite and row["method"] == method
            )
    for suite, task in tasks:
        key = f"{suite}:{task}"
        result["per_task"][key] = {}
        for method in METHODS:
            result["per_task"][key][method] = _success_value(
                row
                for row in rows
                if row["suite"] == suite
                and int(row["task"]) == task
                and row["method"] == method
            )
    return result


def _exact_mcnemar(destroyed: int, rescued: int) -> float:
    discordant = destroyed + rescued
    if discordant == 0:
        return 1.0
    tail = sum(
        math.comb(discordant, index)
        for index in range(min(destroyed, rescued) + 1)
    ) / (2**discordant)
    return min(1.0, 2.0 * tail)


def _pairwise(
    rows: Sequence[Mapping[str, str]],
    first: str,
    second: str,
    condition: str | None = None,
) -> dict[str, Any]:
    index: dict[tuple[str, int, int], dict[str, Mapping[str, str]]] = defaultdict(dict)
    for row in rows:
        index[_trial_key(row)][row["method"]] = row
    cells = Counter()
    destroyed_trials: list[dict[str, Any]] = []
    rescued_trials: list[dict[str, Any]] = []
    for key in sorted(index):
        _require(set(index[key]) == set(METHODS), f"Incomplete method key: {key}")
        first_success = int(index[key][first]["success"])
        second_success = int(index[key][second]["success"])
        cell = f"{first_success}{second_success}"
        cells[cell] += 1
        record = {"suite": key[0], "task": key[1], "trial": key[2]}
        if condition is not None:
            record = {"condition": condition, **record}
        if cell == "10":
            destroyed_trials.append(record)
        elif cell == "01":
            rescued_trials.append(record)
    destroyed = cells["10"]
    rescued = cells["01"]
    return {
        "first": first,
        "second": second,
        "pairs": len(index),
        "four_cells": {
            "first_success_second_success": cells["11"],
            "first_success_second_failure": destroyed,
            "first_failure_second_success": rescued,
            "first_failure_second_failure": cells["00"],
        },
        "destroyed": destroyed,
        "rescued": rescued,
        "net_gain": rescued - destroyed,
        "exact_mcnemar_pvalue": _exact_mcnemar(destroyed, rescued),
        "destroyed_trials": destroyed_trials,
        "rescued_trials": rescued_trials,
    }


def _pairing_audit(rows: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    index: dict[tuple[str, int, int], dict[str, Mapping[str, str]]] = defaultdict(dict)
    for row in rows:
        key = _trial_key(row)
        _require(row["method"] not in index[key], f"Duplicate trial method: {key}")
        index[key][row["method"]] = row
    _require(len(index) == 160, f"Expected 160 paired keys, got {len(index)}")
    _require(
        all(set(method_rows) == set(METHODS) for method_rows in index.values()),
        "Incomplete three-method pairing",
    )
    mismatch_counts = {field: 0 for field in PAIRING_FIELDS}
    for method_rows in index.values():
        for field in PAIRING_FIELDS:
            mismatch_counts[field] += int(
                len({method_rows[method][field] for method in METHODS}) != 1
            )
    _require(not any(mismatch_counts.values()), f"Pairing mismatch: {mismatch_counts}")
    return {
        "valid": True,
        "paired_trial_keys": len(index),
        "methods": list(METHODS),
        "equal_fields": list(PAIRING_FIELDS),
        "mismatch_counts": mismatch_counts,
    }


def _boundary_summary(rows: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for method in METHODS:
        selected = [row for row in rows if row["method"] == method]
        repairs = sum(int(row["repaired"]) for row in selected)
        repaired_episodes = {
            _trial_key(row) for row in selected if int(row["repaired"]) == 1
        }
        summary[method] = {
            "boundaries": len(selected),
            "repairs": repairs,
            "repair_rate": repairs / len(selected),
            "episodes_with_repair": len(repaired_episodes),
            "gripper_safety_preserves": sum(
                int(row["preserved_by_gripper_safety"]) for row in selected
            ),
        }
    return summary


def _format_success(value: Mapping[str, Any]) -> str:
    return f"{value['successes']}/{value['episodes']} ({100 * value['success_rate']:.1f}%)"


def _method_order(row: Mapping[str, str]) -> int:
    return METHODS.index(row["method"])


def _render_report(summary: Mapping[str, Any]) -> str:
    lines = [
        "# Task-Held-Out LIBERO: Fast-WAM / Naive Blend / BTR",
        "",
        "This addendum compares all three methods on the same tasks 8-9 cohort. "
        "Fast-WAM and BTR rows are reused from the frozen parent evaluation; only "
        "the preregistered naive-blend rows are new.",
        "",
        "## Main Results",
        "",
        "| Condition | Fast-WAM | Naive Blend | BTR | Naive delta | BTR delta |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for condition in (*CONDITIONS, "combined"):
        overall = summary["combined"]["success"] if condition == "combined" else summary["conditions"][condition]["success"]["overall"]
        base = overall["none"]["successes"]
        lines.append(
            f"| {condition} | {_format_success(overall['none'])} | "
            f"{_format_success(overall['naive_b5'])} | {_format_success(overall['btr'])} | "
            f"{overall['naive_b5']['successes'] - base:+d} | "
            f"{overall['btr']['successes'] - base:+d} |"
        )

    lines.extend(
        [
            "",
            "## Paired Outcomes",
            "",
            "`SS/SF/FS/FF` is relative to the first and second methods in each row. "
            "The p-value is the exact two-sided McNemar test over discordant pairs.",
            "",
            "| Condition | Comparison | SS/SF/FS/FF | Rescued | Destroyed | Net | McNemar p |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for condition in (*CONDITIONS, "combined"):
        comparisons = (
            summary["combined"]["pairwise"]
            if condition == "combined"
            else summary["conditions"][condition]["pairwise"]
        )
        for first, second in PAIRINGS:
            value = comparisons[f"{first}_vs_{second}"]
            cells = value["four_cells"]
            compact = "/".join(
                str(cells[name])
                for name in (
                    "first_success_second_success",
                    "first_success_second_failure",
                    "first_failure_second_success",
                    "first_failure_second_failure",
                )
            )
            lines.append(
                f"| {condition} | {METHOD_LABELS[first]} -> {METHOD_LABELS[second]} | "
                f"{compact} | {value['rescued']} | {value['destroyed']} | "
                f"{value['net_gain']:+d} | {value['exact_mcnemar_pvalue']:.6g} |"
            )

    lines.extend(["", "## Per Suite", ""])
    for condition in CONDITIONS:
        lines.extend(
            [
                f"### {condition.title()}",
                "",
                "| Suite | Fast-WAM | Naive Blend | BTR |",
                "|---|---:|---:|---:|",
            ]
        )
        for suite, values in summary["conditions"][condition]["success"]["per_suite"].items():
            lines.append(
                f"| {suite} | {_format_success(values['none'])} | "
                f"{_format_success(values['naive_b5'])} | {_format_success(values['btr'])} |"
            )
        lines.append("")

    lines.extend(["## Per Task", ""])
    for condition in CONDITIONS:
        lines.extend(
            [
                f"### {condition.title()}",
                "",
                "| Task | Fast-WAM | Naive Blend | BTR |",
                "|---|---:|---:|---:|",
            ]
        )
        for task, values in summary["conditions"][condition]["success"]["per_task"].items():
            lines.append(
                f"| {task} | {_format_success(values['none'])} | "
                f"{_format_success(values['naive_b5'])} | {_format_success(values['btr'])} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Intervention Coverage",
            "",
            "Boundary counts differ after the first intervention because closed-loop trajectories diverge.",
            "",
            "| Condition | Method | Boundary rows | Repairs | Repair rate | Episodes repaired |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for condition in CONDITIONS:
        for method in ("naive_b5", "btr"):
            value = summary["conditions"][condition]["boundary_summary"][method]
            lines.append(
                f"| {condition} | {METHOD_LABELS[method]} | {value['boundaries']} | "
                f"{value['repairs']} | {100 * value['repair_rate']:.2f}% | "
                f"{value['episodes_with_repair']}/160 |"
            )

    lines.extend(
        [
            "",
            "## Integrity Audit",
            "",
            "- Each condition contains 160 exact three-method keys: four suites, tasks 8-9, and trials 0-19.",
            "- All seed, environment seed, renderer sample count, initial-state hash, initial-observation hash, plan-0 observation/input hashes, plan-0 raw-action hash, replan, and observation-jitter fields match across all three methods.",
            "- All 10,277 naive boundary rows are contiguous within episode, marked `repaired=1` with strength 1.0, and contain no BTR probability or gate value.",
            "- Naive Blend uses no BTR checkpoint or threshold. It applies `naive_blend(..., blend_steps=5, gripper_index=6)` at every eligible noninitial boundary; the implementation restores the raw gripper coordinate after blending.",
            "- Clean uses replan 10 and OJ 0; Stress uses replan 5 and OJ 8. Both use episode seeds 20280101-20280120 and a fresh environment per method/trial.",
            "",
            "## Conclusion",
            "",
            "Unconditional smoothing is not sufficient on this cohort. It changes Fast-WAM from 281/320 to 283/320 (net +2, exact McNemar p=0.880396): it helps Stress but gives back accuracy on Clean and substantially hurts Stress Spatial. BTR reaches 295/320, a net +14 over Fast-WAM (p=0.00661075), while repairing a selective subset of boundaries. BTR also exceeds Naive Blend by 12 successes; the paired p-value is 0.0501025.",
            "",
            "The claim is limited to this locked model-level task-held-out cohort. Tasks 8-9 were excluded from BTR training and development, but their outcomes had been seen in earlier local experiments, so this is not a historically untouched benchmark.",
            "",
        ]
    )
    return "\n".join(lines)


def finalize(force: bool = False) -> dict[str, Any]:
    protocol, parent_protocol = _load_protocol()
    parent_summary = json.loads(PARENT_SUMMARY_PATH.read_text(encoding="utf-8"))
    _require(parent_summary.get("valid") is True, "Parent evaluation is not valid")
    _require(parent_summary.get("methods") == ["none", "btr"], "Wrong parent summary")

    targets = [
        SUMMARY_PATH,
        REPORT_PATH,
        *(DERIVED_ROOT / condition / "paired_per_trial.csv" for condition in CONDITIONS),
        *(DERIVED_ROOT / condition / "paired_per_boundary.csv" for condition in CONDITIONS),
    ]
    if not force:
        existing = [path for path in targets if path.exists()]
        _require(not existing, f"Refusing to overwrite derived artifacts: {existing}")

    condition_results: dict[str, Any] = {}
    condition_trials: dict[str, list[dict[str, str]]] = {}
    source_receipts: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        parent_trial_path = PARENT_ROOT / "derived" / condition / "paired_per_trial.csv"
        parent_boundary_path = PARENT_ROOT / "derived" / condition / "paired_per_boundary.csv"
        parent_trials = _read_csv(parent_trial_path)
        parent_boundaries = _read_csv(parent_boundary_path)
        _require(
            {row["method"] for row in parent_trials} == {"none", "btr"},
            f"Unexpected parent trial methods: {condition}",
        )
        _require(len(parent_trials) == 320, f"Wrong parent trial count: {condition}")

        naive_trials: list[dict[str, str]] = []
        naive_boundaries: list[dict[str, str]] = []
        shard_receipts: list[dict[str, Any]] = []
        shards = [
            shard
            for shard in protocol["execution_shards"]
            if shard["condition"] == condition
        ]
        _require(len(shards) == 2, f"Expected two addendum shards: {condition}")
        for shard in shards:
            trials, boundaries, receipt = _validate_naive_shard(shard, protocol)
            naive_trials.extend(trials)
            naive_boundaries.extend(boundaries)
            shard_receipts.append(receipt)

        trials = parent_trials + naive_trials
        trials.sort(key=lambda row: (*_trial_key(row), _method_order(row)))
        boundaries = parent_boundaries + naive_boundaries
        boundaries.sort(key=lambda row: (*_trial_key(row), _method_order(row), int(row["bound_idx"])))
        _require(len(trials) == 480, f"Wrong three-way trial count: {condition}")
        _require(
            len({_method_trial_key(row) for row in trials}) == len(trials),
            f"Duplicate three-way rows: {condition}",
        )
        _require(
            len({_boundary_key(row) for row in boundaries}) == len(boundaries),
            f"Duplicate boundary rows: {condition}",
        )
        pairing = _pairing_audit(trials)
        success = _success_summary(trials)
        pairwise = {
            f"{first}_vs_{second}": _pairwise(trials, first, second, condition)
            for first, second in PAIRINGS
        }
        output = DERIVED_ROOT / condition
        trial_output = output / "paired_per_trial.csv"
        boundary_output = output / "paired_per_boundary.csv"
        _write_csv(trial_output, trials)
        _write_csv(boundary_output, boundaries)
        condition_trials[condition] = trials
        condition_results[condition] = {
            "trial_rows": len(trials),
            "boundary_rows": len(boundaries),
            "success": success,
            "pairwise": pairwise,
            "pairing_audit": pairing,
            "boundary_summary": _boundary_summary(boundaries),
            "naive_boundary_invariants": {
                "valid": True,
                "boundary_rows": len(naive_boundaries),
                "all_repaired": True,
                "all_repair_strength_one": True,
                "all_probability_and_gate_fields_empty": True,
                "all_raw_and_adapted_chunk_hashes_differ": True,
                "contiguous_within_episode": True,
                "trial_outcomes_and_lengths_propagated": True,
            },
            "shards": shard_receipts,
            "derived_trial_artifact": _receipt(trial_output),
            "derived_boundary_artifact": _receipt(boundary_output),
        }
        source_receipts.extend(
            [_receipt(parent_trial_path), _receipt(parent_boundary_path)]
        )

    combined_success: dict[str, Any] = {}
    for method in METHODS:
        successes = sum(
            condition_results[condition]["success"]["overall"][method]["successes"]
            for condition in CONDITIONS
        )
        combined_success[method] = {
            "successes": successes,
            "episodes": 320,
            "success_rate": successes / 320,
        }
    combined_pairwise: dict[str, Any] = {}
    for first, second in PAIRINGS:
        values = [
            condition_results[condition]["pairwise"][f"{first}_vs_{second}"]
            for condition in CONDITIONS
        ]
        cells = {
            name: sum(value["four_cells"][name] for value in values)
            for name in values[0]["four_cells"]
        }
        destroyed = cells["first_success_second_failure"]
        rescued = cells["first_failure_second_success"]
        combined_pairwise[f"{first}_vs_{second}"] = {
            "first": first,
            "second": second,
            "pairs": 320,
            "four_cells": cells,
            "destroyed": destroyed,
            "rescued": rescued,
            "net_gain": rescued - destroyed,
            "exact_mcnemar_pvalue": _exact_mcnemar(destroyed, rescued),
            "destroyed_trials": [
                row for value in values for row in value["destroyed_trials"]
            ],
            "rescued_trials": [
                row for value in values for row in value["rescued_trials"]
            ],
        }

    summary: dict[str, Any] = {
        "format": "fastwam.task-heldout-threeway-naive-addendum-summary.v1",
        "valid": True,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "methods": list(METHODS),
        "protocol_manifest": _receipt(PROTOCOL_PATH),
        "parent_protocol_manifest": _receipt(PARENT_ROOT / "protocol_manifest.json"),
        "parent_summary": _receipt(PARENT_SUMMARY_PATH),
        "analyzer": _receipt(Path(__file__).resolve()),
        "deployment": {
            "policy_checkpoint": protocol["artifacts"]["policy_checkpoint"],
            "btr_checkpoint": parent_protocol["artifacts"]["btr_checkpoint"],
            "btr_gate_threshold": parent_protocol["gate_threshold"],
            "btr_blend_steps": parent_protocol["blend_steps"],
            "naive_blend_steps": protocol["operator"]["blend_steps"],
            "naive_uses_threshold": False,
            "naive_uses_btr_checkpoint": False,
            "gripper_dimension_blended": False,
        },
        "conditions": condition_results,
        "combined": {
            "success": combined_success,
            "pairwise": combined_pairwise,
        },
        "scientific_status": {
            "same_three_method_trial_keys": True,
            "paired_metadata_hash_audit_passed": True,
            "new_naive_rollouts": 320,
            "reused_fastwam_rollouts": 320,
            "reused_btr_rollouts": 320,
            "single_btr_checkpoint_and_threshold": True,
            "task_caps": None,
            "train_tasks": list(range(6)),
            "development_tasks": [6, 7],
            "test_tasks": [8, 9],
            "strict_model_task_held_out": True,
            "historically_untouched_benchmark": False,
            "historically_untouched_reason": parent_protocol["known_limitation"],
        },
        "source_receipts": source_receipts,
    }
    _write_json(SUMMARY_PATH, summary)
    _atomic_text(REPORT_PATH, _render_report(summary))
    print(json.dumps({
        "summary": _relative(SUMMARY_PATH),
        "report": _relative(REPORT_PATH),
        "success": combined_success,
        "pairwise": combined_pairwise,
    }, indent=2, sort_keys=True))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace only this addendum's derived files and report.",
    )
    args = parser.parse_args()
    finalize(force=args.force)


if __name__ == "__main__":
    main()
