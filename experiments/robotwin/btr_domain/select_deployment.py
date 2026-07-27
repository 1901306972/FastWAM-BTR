#!/usr/bin/env python3
"""Recompute the frozen RoboTwin seed and threshold selection on Development."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PROTOCOL = Path(__file__).with_name("evaluation_protocol.json")


def _resolve(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _portable(path: Path) -> str:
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


def _selection_content(value: Any) -> Any:
    """Remove locations that may change when a release tree is reorganized."""

    if isinstance(value, dict):
        ignored = {"checkpoint", "dataset_audit", "protocol", "protocol_sha256", "training_metrics"}
        return {
            key: _selection_content(child)
            for key, child in value.items()
            if key not in ignored
        }
    if isinstance(value, list):
        return [_selection_content(child) for child in value]
    return value


def _best_balanced_threshold(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], float]:
    ranked: list[tuple[tuple[float, float, float], dict[str, Any], float]] = []
    for row in rows:
        negative = int(row["tn"]) + int(row["fp"])
        if negative <= 0:
            raise ValueError("Development threshold row has no negative labels")
        specificity = int(row["tn"]) / negative
        balanced_accuracy = 0.5 * (float(row["recall"]) + specificity)
        key = (
            balanced_accuracy,
            -float(row["trigger_rate"]),
            float(row["threshold"]),
        )
        ranked.append((key, row, balanced_accuracy))
    _, selected, score = max(ranked, key=lambda item: item[0])
    return selected, score


def build_selection(protocol_path: Path) -> dict[str, Any]:
    protocol_path = protocol_path.resolve()
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("protocol_id") != "robotwin_btr_evaluation":
        raise ValueError("Unexpected protocol ID")

    artifacts = protocol["artifacts"]
    candidate_root = _resolve(artifacts["candidate_training_root"])
    dataset_audit = _resolve(artifacts["dataset_root"]) / "dataset_audit.json"
    candidates: list[dict[str, Any]] = []
    details: dict[int, tuple[dict[str, Any], Path, str]] = {}

    for seed_value in protocol["training"]["seeds"]:
        seed = int(seed_value)
        run_root = candidate_root / "task_episode_balanced" / f"seed_{seed}"
        record_path = run_root / "run_record.json"
        record = json.loads(record_path.read_text(encoding="utf-8"))
        checkpoint = run_root / "btr.pt"
        metrics_path = run_root / "training_metrics.json"
        if _sha256(checkpoint) != record["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint hash mismatch for seed {seed}")
        if _sha256(metrics_path) != record["metrics_sha256"]:
            raise ValueError(f"Metrics hash mismatch for seed {seed}")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        threshold_row, balanced_accuracy = _best_balanced_threshold(
            metrics["development_report"]["threshold_sweep"]
        )
        candidates.append(
            {
                "balanced_accuracy": balanced_accuracy,
                "best_balanced_threshold": float(threshold_row["threshold"]),
                "checkpoint": _portable(checkpoint),
                "checkpoint_sha256": record["checkpoint_sha256"],
                "macro_task_auc_gate": float(record["best_metrics"]["selection_score"]),
                "seed": seed,
                "trigger_rate": float(threshold_row["trigger_rate"]),
            }
        )
        details[seed] = (threshold_row, metrics_path, record["metrics_sha256"])

    selected_candidate = max(
        candidates,
        key=lambda row: (
            row["macro_task_auc_gate"],
            row["balanced_accuracy"],
            -row["trigger_rate"],
            row["best_balanced_threshold"],
            -row["seed"],
        ),
    )
    selected_seed = int(selected_candidate["seed"])
    threshold_row, metrics_path, metrics_sha256 = details[selected_seed]
    negative = int(threshold_row["tn"]) + int(threshold_row["fp"])
    selected = {
        "balanced_accuracy": selected_candidate["balanced_accuracy"],
        "checkpoint": selected_candidate["checkpoint"],
        "checkpoint_sha256": selected_candidate["checkpoint_sha256"],
        "fn": int(threshold_row["fn"]),
        "fp": int(threshold_row["fp"]),
        "macro_task_auc_gate": selected_candidate["macro_task_auc_gate"],
        "precision": float(threshold_row["precision"]),
        "recall": float(threshold_row["recall"]),
        "seed": selected_seed,
        "selected_gate_threshold": selected_candidate["best_balanced_threshold"],
        "specificity": int(threshold_row["tn"]) / negative,
        "tn": int(threshold_row["tn"]),
        "tp": int(threshold_row["tp"]),
        "training_metrics": _portable(metrics_path),
        "training_metrics_sha256": metrics_sha256,
        "trigger_rate": float(threshold_row["trigger_rate"]),
    }
    return {
        "candidates": candidates,
        "dataset_audit": _portable(dataset_audit),
        "dataset_audit_sha256": _sha256(dataset_audit),
        "held_out_outcomes_used_for_selection": False,
        "protocol": _portable(protocol_path),
        "protocol_sha256": _sha256(protocol_path),
        "schema_version": 2,
        "selected": selected,
        "selection_locked_before_held_out_test": True,
        "selection_rule": {
            "balanced_accuracy_definition": "0.5 * (recall + specificity)",
            "checkpoint": "Retain the seed with the highest development macro-task gate AUC from the frozen five-seed training run.",
            "threshold": "For the selected checkpoint, maximize overall boundary balanced accuracy on the external task-disjoint development CSV over 0.05 through 0.90 in increments of 0.01; ties prefer lower trigger rate and then higher threshold.",
        },
        "valid": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--check-existing", action="store_true")
    args = parser.parse_args()
    protocol_path = args.protocol.resolve()
    result = build_selection(protocol_path)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    output = (
        args.output.expanduser().resolve()
        if args.output is not None
        else _resolve(protocol["artifacts"]["training_root"]) / "deployment_selection.json"
    )
    if args.check_existing:
        existing = json.loads(output.read_text(encoding="utf-8"))
        if _selection_content(existing) != _selection_content(result):
            raise ValueError(f"Existing selection differs from recomputation: {output}")
        print(json.dumps({"valid": True, "selection": _portable(output)}, sort_keys=True))
        return 0
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite selection: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
