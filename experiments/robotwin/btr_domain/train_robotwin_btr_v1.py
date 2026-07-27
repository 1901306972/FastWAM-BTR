#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.libero.btr_v3d.train_btr_net import train_btr_net  # noqa: E402


DEFAULT_PROTOCOL = Path(__file__).with_name("protocol_v1.json")


def _resolve(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _portable(path: Path) -> str:
    resolved = path.expanduser().resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _thresholds(spec: dict[str, Any]) -> tuple[float, ...]:
    start = Decimal(str(spec["threshold_start"]))
    stop = Decimal(str(spec["threshold_stop"]))
    step = Decimal(str(spec["threshold_step"]))
    values: list[float] = []
    value = start
    while value <= stop:
        values.append(float(value))
        value += step
    return tuple(values)


def _load(protocol_path: Path) -> tuple[dict[str, Any], dict[str, Any], Path, Path, Path]:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    dataset_root = _resolve(protocol["artifacts"]["dataset_root"])
    audit_path = dataset_root / "dataset_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("valid") is not True:
        raise ValueError("Dataset audit is not valid")
    if audit["leakage_audit"] != {
        "train_development_task_overlap": [],
        "held_out_test_tasks_present": [],
        "duplicate_boundary_ids": 0,
    }:
        raise ValueError("Dataset leakage audit failed")
    train_path = _resolve(audit["outputs"]["train"]["path"])
    development_path = _resolve(audit["outputs"]["development"]["path"])
    if _sha256(train_path) != audit["outputs"]["train"]["sha256"]:
        raise ValueError("Training CSV hash mismatch")
    if _sha256(development_path) != audit["outputs"]["development"]["sha256"]:
        raise ValueError("Development CSV hash mismatch")
    return protocol, audit, audit_path, train_path, development_path


def _run_seed(protocol_path: Path, seed: int, device: str) -> dict[str, Any]:
    protocol, audit, audit_path, train_path, development_path = _load(protocol_path)
    training = protocol["training"]
    allowed = [int(value) for value in training["seeds"]]
    if seed not in allowed:
        raise ValueError(f"Seed {seed} is not frozen in {allowed}")
    output_root = _resolve(protocol["artifacts"]["training_root"])
    run_dir = output_root / "task_episode_balanced" / f"seed_{seed}"
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite training output: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = run_dir / "btr_robotwin.pt"
    metrics = run_dir / "training_metrics.json"
    result = train_btr_net(
        data_csv=None,
        train_data_csv=train_path,
        development_data_csv=development_path,
        output_path=checkpoint,
        metrics_path=metrics,
        epochs=int(training["epochs"]),
        lr=float(training["lr"]),
        batch_size=int(training["batch_size"]),
        seed=seed,
        split_seed=0,
        train_fraction=1.0,
        split_mode="task",
        selection_metric=str(training["checkpoint_selection_metric"]),
        source_filter="all",
        sampling_mode=str(training["sampling_mode"]),
        normalization_basis=str(training["normalization_basis"]),
        class_weight_basis=str(training["class_weight_basis"]),
        threshold_values=_thresholds(training),
        threshold_selection_metric=str(training["threshold_selection_metric"]),
        device=device,
    )
    record = {
        "schema_version": 1,
        "valid": True,
        "protocol": _portable(protocol_path),
        "protocol_sha256": _sha256(protocol_path),
        "dataset_audit": _portable(audit_path),
        "dataset_audit_sha256": _sha256(audit_path),
        "seed": seed,
        "checkpoint": _portable(checkpoint),
        "checkpoint_sha256": _sha256(checkpoint),
        "metrics": _portable(metrics),
        "metrics_sha256": _sha256(metrics),
        "best_metrics": result["best_metrics"],
        "development_report": result["development_report"],
    }
    record_path = run_dir / "run_record.json"
    record_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2, sort_keys=True))
    return record


def _finalize(protocol_path: Path) -> dict[str, Any]:
    protocol, _, audit_path, _, _ = _load(protocol_path)
    output_root = _resolve(protocol["artifacts"]["training_root"])
    selection_path = output_root / "deployment_selection.json"
    if selection_path.exists():
        raise FileExistsError(f"Refusing to overwrite selection: {selection_path}")
    candidates = []
    for seed in protocol["training"]["seeds"]:
        record_path = output_root / "task_episode_balanced" / f"seed_{seed}" / "run_record.json"
        record = json.loads(record_path.read_text(encoding="utf-8"))
        checkpoint = _resolve(record["checkpoint"])
        metrics = _resolve(record["metrics"])
        if _sha256(checkpoint) != record["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint hash mismatch for seed {seed}")
        if _sha256(metrics) != record["metrics_sha256"]:
            raise ValueError(f"Metrics hash mismatch for seed {seed}")
        report = record["development_report"]
        candidates.append(
            {
                "seed": int(seed),
                "checkpoint": _portable(checkpoint),
                "checkpoint_sha256": record["checkpoint_sha256"],
                "best_epoch": int(record["best_metrics"]["epoch"]),
                "macro_task_auc_gate": float(record["best_metrics"]["selection_score"]),
                "selected_gate_threshold": float(report["selected_gate_threshold"]),
                "macro_task_f1": float(report["threshold_selection_score"]),
                "overall_trigger_rate": float(report["overall"]["trigger_rate"]),
                "overall_precision": float(report["overall"]["precision"]),
                "overall_recall": float(report["overall"]["recall"]),
                "overall_f1": float(report["overall"]["f1"]),
            }
        )
    selected = max(
        candidates,
        key=lambda row: (
            row["macro_task_auc_gate"],
            row["macro_task_f1"],
            -row["overall_trigger_rate"],
            row["selected_gate_threshold"],
            -row["seed"],
        ),
    )
    result = {
        "schema_version": 1,
        "valid": True,
        "selection_locked_before_held_out_test": True,
        "protocol": _portable(protocol_path),
        "protocol_sha256": _sha256(protocol_path),
        "dataset_audit": _portable(audit_path),
        "dataset_audit_sha256": _sha256(audit_path),
        "selection_rule": protocol["training"],
        "candidates": candidates,
        "selected": selected,
    }
    selection_path.parent.mkdir(parents=True, exist_ok=True)
    selection_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--finalize-only", action="store_true")
    args = parser.parse_args()
    if args.finalize_only == (args.seed is not None):
        parser.error("Pass exactly one of --seed or --finalize-only")
    protocol_path = args.protocol.resolve()
    if args.finalize_only:
        _finalize(protocol_path)
    else:
        assert args.seed is not None
        _run_seed(protocol_path, args.seed, args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
