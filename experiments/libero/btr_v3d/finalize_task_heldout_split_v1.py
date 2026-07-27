#!/usr/bin/env python3
"""Finalize task-held-out BTR results with the locked LIBERO-10 split addendum."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[3]
for _root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

from experiments.libero.btr_v3d import evaluate_task_heldout_btr_v1 as base  # noqa: E402
from experiments.libero.btr_v3d.evaluation_utils import (  # noqa: E402
    _boundary_summary,
    _stratified_success,
    audit_first_divergence,
    audit_pairing,
    exact_mcnemar_pvalue,
    paired_outcomes,
)
from fastwam.cbar.hashing import file_sha256  # noqa: E402
from fastwam.cbar.manifest import write_manifest_atomic  # noqa: E402


DEFAULT_ADDENDUM = base.OUTPUT_ROOT / "stress_libero10_execution_split_manifest.json"
SUMMARY_PATH = base.OUTPUT_ROOT / "derived" / "comparison_summary.json"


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
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No rows in {path}")
    return rows


def _one_csv(root: Path, prefix: str) -> Path:
    paths = sorted(root.glob(f"{prefix}*.csv"))
    if len(paths) != 1:
        raise ValueError(f"Expected one {prefix} CSV in {root}, found {paths}")
    return paths[0]


def _receipt(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "sha256": _sha256(path),
        "size": path.stat().st_size,
    }


def _load_addendum(path: Path) -> dict[str, Any]:
    addendum = json.loads(path.read_text(encoding="utf-8"))
    if (
        addendum.get("manifest_id")
        != "task_heldout_stress_libero10_execution_split_v1"
        or addendum.get("status") != "frozen_before_split_execution"
    ):
        raise ValueError("Unexpected execution split addendum")
    protocol_path = _resolve(addendum["base_protocol"]["path"])
    if _sha256(protocol_path) != addendum["base_protocol"]["sha256"]:
        raise ValueError("Base protocol changed after split lock")
    checkpoint = _resolve(addendum["method"]["checkpoint"])
    if _sha256(checkpoint) != addendum["method"]["checkpoint_sha256"]:
        raise ValueError("BTR checkpoint changed after split lock")
    stress_eval = _resolve(addendum["runtime"]["stress_eval_path"])
    if _sha256(stress_eval) != addendum["runtime"]["stress_eval_sha256"]:
        raise ValueError("Stress evaluator changed after split lock")

    expected = {(8, trial) for trial in range(20)} | {(9, trial) for trial in range(20)}
    observed: set[tuple[int, int]] = set()
    for shard in addendum["shards"]:
        task = int(shard["task"])
        for trial in shard["trial_ids"]:
            key = (task, int(trial))
            if key in observed:
                raise ValueError(f"Duplicate key in split addendum: {key}")
            observed.add(key)
    if observed != expected:
        raise ValueError("Split addendum does not cover exactly LIBERO-10 tasks 8-9")
    return addendum


def _validate_split_shard(
    shard: Mapping[str, Any],
    addendum: Mapping[str, Any],
    protocol: Mapping[str, Any],
) -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, Any]]:
    root = _resolve(str(shard["output_directory"]))
    trial_path = _one_csv(root, "per_trial")
    boundary_path = _one_csv(root, "per_boundary")
    provenance_path = root / "provenance.json"
    if not provenance_path.is_file():
        raise FileNotFoundError(provenance_path)
    trials = _read_csv(trial_path)
    boundaries = _read_csv(boundary_path)
    task = int(shard["task"])
    trial_ids = [int(value) for value in shard["trial_ids"]]
    expected = {("libero_10", task, trial, "btr") for trial in trial_ids}
    observed = {
        (row["suite"], int(row["task"]), int(row["trial"]), row["method"])
        for row in trials
    }
    if observed != expected or len(trials) != len(expected):
        raise ValueError(f"Split trial coverage mismatch: {shard['id']}")
    boundary_keys = {
        (row["suite"], int(row["task"]), int(row["trial"])) for row in boundaries
    }
    if boundary_keys != {key[:3] for key in expected}:
        raise ValueError(f"Split boundary coverage mismatch: {shard['id']}")
    for key in sorted(boundary_keys):
        indices = sorted(
            int(row["bound_idx"])
            for row in boundaries
            if (row["suite"], int(row["task"]), int(row["trial"])) == key
        )
        if indices != list(range(len(indices))):
            raise ValueError(f"Non-contiguous split boundaries: {shard['id']} {key}")

    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    runtime_protocol = provenance["protocol"]
    expected_tasks = (
        [["libero_10", 8], ["libero_10", 9]]
        if shard["id"] == "task8_trials0_4_existing_main"
        else [["libero_10", task]]
    )
    expected_trial_indices = (
        list(range(20))
        if shard["id"] == "task8_trials0_4_existing_main"
        else trial_ids
    )
    checks = {
        "methods": ["btr"],
        "tasks": expected_tasks,
        "trial_indices": expected_trial_indices,
        "seed": int(addendum["environment"]["base_seed"]),
        "replan_steps": int(addendum["environment"]["replan"]),
        "obs_jitter": int(addendum["environment"]["observation_jitter"]),
        "gate_thresh": float(addendum["method"]["gate_threshold"]),
        "offscreen_samples": int(addendum["environment"]["offscreen_samples"]),
    }
    for field, expected_value in checks.items():
        if runtime_protocol.get(field) != expected_value:
            raise ValueError(
                f"Split runtime drift {shard['id']} {field}: "
                f"{runtime_protocol.get(field)!r} != {expected_value!r}"
            )
    artifacts = provenance["artifacts"]
    for name in ("policy_checkpoint", "dataset_stats", "btr_checkpoint"):
        if artifacts[name]["sha256"] != protocol["artifacts"][name]["sha256"]:
            raise ValueError(f"Split artifact mismatch {shard['id']}: {name}")
    expected_preregistration = (
        addendum["base_protocol"]["sha256"]
        if shard["id"] == "task8_trials0_4_existing_main"
        else _sha256(DEFAULT_ADDENDUM)
    )
    if artifacts["preregistration"]["sha256"] != expected_preregistration:
        raise ValueError(f"Split preregistration mismatch: {shard['id']}")
    return (
        trials,
        boundaries,
        {
            "shard_id": shard["id"],
            "task": task,
            "trial_ids": trial_ids,
            "successes": sum(int(row["success"]) for row in trials),
            "trial_rows": len(trials),
            "boundary_rows": len(boundaries),
            "trial_artifact": _receipt(trial_path),
            "boundary_artifact": _receipt(boundary_path),
            "provenance_artifact": _receipt(provenance_path),
        },
    )


def _canonical_baseline(
    protocol: Mapping[str, Any], condition: str
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    trials = [
        row
        for row in _read_csv(
            base._artifact_path(protocol["canonical_controls"][condition]["per_trial"])
        )
        if row["method"] == "none"
    ]
    boundaries = [
        row
        for row in _read_csv(
            base._artifact_path(protocol["canonical_controls"][condition]["per_boundary"])
        )
        if row["method"] == "none"
    ]
    return trials, boundaries


def _normal_btr(
    protocol: Mapping[str, Any], condition: str, suites: Sequence[str]
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, Any]]]:
    trials: list[dict[str, str]] = []
    boundaries: list[dict[str, str]] = []
    receipts: list[dict[str, Any]] = []
    for suite in suites:
        shard = base._shard(protocol, condition, suite)
        receipt = base.validate_shard(shard, protocol)
        if receipt is None:
            raise ValueError(f"Incomplete ordinary shard: {condition}/{suite}")
        trial_path, boundary_path, provenance_path = base._output_paths(shard)
        trials.extend(_read_csv(trial_path))
        boundaries.extend(_read_csv(boundary_path))
        receipts.append(
            {
                **receipt,
                "trial_artifact": _receipt(trial_path),
                "boundary_artifact": _receipt(boundary_path),
                "provenance_artifact": _receipt(provenance_path),
            }
        )
    return trials, boundaries, receipts


def _sort_rows(
    trials: list[dict[str, str]], boundaries: list[dict[str, str]]
) -> None:
    trials.sort(
        key=lambda row: (
            row["suite"], int(row["task"]), int(row["trial"]), row["method"]
        )
    )
    boundaries.sort(
        key=lambda row: (
            row["suite"],
            int(row["task"]),
            int(row["trial"]),
            row["method"],
            int(row["bound_idx"]),
        )
    )


def _four_cells(value: Mapping[str, Any]) -> dict[str, int]:
    return {
        "baseline_success_btr_success": int(
            value["control_success_treatment_success"]
        ),
        "baseline_success_btr_failure": int(
            value["control_success_treatment_failure"]
        ),
        "baseline_failure_btr_success": int(
            value["control_failure_treatment_success"]
        ),
        "baseline_failure_btr_failure": int(
            value["control_failure_treatment_failure"]
        ),
    }


def _format_rate(value: Mapping[str, Any]) -> str:
    return f"{value['successes']}/{value['episodes']} ({100 * value['success_rate']:.1f}%)"


def finalize(
    protocol_path: Path = base.PROTOCOL_PATH,
    addendum_path: Path = DEFAULT_ADDENDUM,
) -> dict[str, Any]:
    protocol_path = protocol_path.resolve()
    addendum_path = addendum_path.resolve()
    protocol = base.load_protocol(protocol_path)
    addendum = _load_addendum(addendum_path)
    if SUMMARY_PATH.exists() or base.REPORT_PATH.exists():
        raise FileExistsError("Refusing to overwrite final task-held-out artifacts")

    conditions: dict[str, Any] = {}
    source_receipts: list[dict[str, Any]] = []
    for condition in base.CONDITIONS:
        baseline_trials, baseline_boundaries = _canonical_baseline(protocol, condition)
        if condition == "clean":
            btr_trials, btr_boundaries, receipts = _normal_btr(
                protocol, condition, base.SUITES
            )
        else:
            btr_trials, btr_boundaries, receipts = _normal_btr(
                protocol,
                condition,
                tuple(suite for suite in base.SUITES if suite != "libero_10"),
            )
            for shard in addendum["shards"]:
                trials, boundaries, receipt = _validate_split_shard(
                    shard, addendum, protocol
                )
                btr_trials.extend(trials)
                btr_boundaries.extend(boundaries)
                receipts.append(receipt)
        trials = baseline_trials + btr_trials
        boundaries = baseline_boundaries + btr_boundaries
        _sort_rows(trials, boundaries)
        pairing = audit_pairing(trials, base.METHODS)
        comparison = paired_outcomes(trials, "none", "btr")
        comparison["four_cells"] = _four_cells(comparison)
        divergence = audit_first_divergence(
            boundaries,
            geometry_threshold=float(protocol["gate_threshold"]),
        )
        output = protocol_path.parent / "derived" / condition
        base._write_csv(output / "paired_per_trial.csv", trials)
        base._write_csv(output / "paired_per_boundary.csv", boundaries)
        conditions[condition] = {
            "trial_rows": len(trials),
            "boundary_rows": len(boundaries),
            "success": _stratified_success(trials),
            "paired": comparison,
            "pairing_audit": pairing,
            "first_divergence_audit": divergence,
            "boundary_summary": _boundary_summary(boundaries),
            "shards": receipts,
        }
        source_receipts.extend(receipts)

    cell_names = (
        "baseline_success_btr_success",
        "baseline_success_btr_failure",
        "baseline_failure_btr_success",
        "baseline_failure_btr_failure",
    )
    combined_cells = {
        name: sum(
            conditions[condition]["paired"]["four_cells"][name]
            for condition in base.CONDITIONS
        )
        for name in cell_names
    }
    destroyed = combined_cells["baseline_success_btr_failure"]
    rescued = combined_cells["baseline_failure_btr_success"]
    combined = {
        method: {
            "successes": sum(
                conditions[condition]["success"]["overall"][method]["successes"]
                for condition in base.CONDITIONS
            ),
            "episodes": 320,
        }
        for method in base.METHODS
    }
    for value in combined.values():
        value["success_rate"] = value["successes"] / value["episodes"]

    summary = {
        "format": "fastwam.task-heldout-btr-closed-loop-summary.v1",
        "valid": True,
        "protocol_manifest": _receipt(protocol_path),
        "execution_split_addendum": _receipt(addendum_path),
        "finalizer": _receipt(Path(__file__).resolve()),
        "methods": list(base.METHODS),
        "deployment": {
            "btr_checkpoint": dict(protocol["artifacts"]["btr_checkpoint"]),
            "gate_threshold": protocol["gate_threshold"],
            "blend_steps": protocol["blend_steps"],
            "gripper_safety_threshold": protocol["gripper_safety_threshold"],
            "single_checkpoint_and_threshold": True,
            "task_caps": None,
        },
        "conditions": conditions,
        "combined": combined,
        "combined_paired": {
            "four_cells": combined_cells,
            "rescued": rescued,
            "destroyed": destroyed,
            "net_gain": rescued - destroyed,
            "exact_mcnemar_pvalue": exact_mcnemar_pvalue(destroyed, rescued),
        },
        "scientific_status": {
            "canonical_baseline_reused": True,
            "new_btr_rollouts": 320,
            "train_tasks": list(range(6)),
            "development_tasks": [6, 7],
            "test_tasks": [8, 9],
            "test_rows_used_for_training_or_selection": 0,
            "strict_model_task_held_out": True,
            "untouched_benchmark": False,
            "untouched_benchmark_reason": protocol["known_limitation"],
            "outcome_blind_operational_sharding": True,
        },
        "source_receipts": source_receipts,
    }
    write_manifest_atomic(SUMMARY_PATH, summary)

    lines = [
        "# Strict Task-Held-Out BTR Evaluation: LIBERO Tasks 8-9",
        "",
        "Train uses tasks 0-5, Development uses tasks 6-7, and evaluation uses tasks 8-9.",
        "The Fast-WAM control is reused from the exact same task/trial/seed cohort.",
        "",
        "| Condition | Fast-WAM | Task-held-out BTR | Rescued | Destroyed | Net | McNemar p |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in base.CONDITIONS:
        value = conditions[condition]
        overall = value["success"]["overall"]
        paired = value["paired"]
        lines.append(
            f"| {condition} | {_format_rate(overall['none'])} | {_format_rate(overall['btr'])} | "
            f"{paired['rescued']} | {paired['destroyed']} | {paired['net_gain']:+d} | "
            f"{paired['exact_mcnemar_pvalue']:.6g} |"
        )
    lines.extend(["", "## Per Suite", ""])
    for condition in base.CONDITIONS:
        lines.extend(
            [
                f"### {condition.title()}",
                "",
                "| Suite | Fast-WAM | Task-held-out BTR |",
                "|---|---:|---:|",
            ]
        )
        for suite in base.SUITES:
            value = conditions[condition]["success"]["per_suite"][suite]
            lines.append(
                f"| {suite} | {_format_rate(value['none'])} | {_format_rate(value['btr'])} |"
            )
        lines.append("")
    lines.extend(["## Per Task", ""])
    for condition in base.CONDITIONS:
        lines.extend(
            [
                f"### {condition.title()}",
                "",
                "| Task | Fast-WAM | Task-held-out BTR |",
                "|---|---:|---:|",
            ]
        )
        for task, value in conditions[condition]["success"]["per_task"].items():
            lines.append(
                f"| {task} | {_format_rate(value['none'])} | {_format_rate(value['btr'])} |"
            )
        lines.append("")
    lines.extend(
        [
            "## Protocol",
            "",
            f"The selected model is seed {protocol['training_selection_receipt']['selected_seed']} "
            f"at global gate threshold {protocol['gate_threshold']:.2f}. The same checkpoint and "
            "threshold are used for all suites and both conditions, without task caps.",
            "",
            "Stress LIBERO-10 was split by fixed task/trial ranges for throughput. The ranges are "
            "key-disjoint and were locked independently of outcomes; every episode still uses a fresh environment.",
            "",
            "Tasks 8-9 are absent from BTR training and Development, but they were observed in earlier "
            "local experiments. This is strict model-level task holdout, not a historically untouched benchmark.",
            "",
        ]
    )
    base.REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=base.PROTOCOL_PATH)
    parser.add_argument("--addendum", type=Path, default=DEFAULT_ADDENDUM)
    args = parser.parse_args()
    finalize(args.protocol, args.addendum)


if __name__ == "__main__":
    main()
