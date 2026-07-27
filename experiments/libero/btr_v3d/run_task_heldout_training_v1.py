#!/usr/bin/env python3
"""Run or finalize the frozen strict task-held-out BTR training."""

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


DEFAULT_MANIFEST = (
    PROJECT_ROOT
    / "experiments/libero/btr_v3d/manifests/workshop_btr_task_heldout_training_v1.json"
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


def _load_manifest(path: Path) -> tuple[dict[str, Any], dict[str, Path]]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("manifest_id") != "workshop_btr_task_heldout_training_v1":
        raise ValueError("Unexpected manifest ID")
    if manifest.get("status") != "frozen_before_training":
        raise ValueError("Training manifest is not frozen")
    inputs: dict[str, Path] = {}
    for name, artifact in manifest["frozen_inputs"].items():
        artifact_path = _resolve(artifact["path"])
        if not artifact_path.is_file() or _sha256(artifact_path) != artifact["sha256"]:
            raise ValueError(f"Frozen input mismatch: {name}")
        inputs[name] = artifact_path
    audit = json.loads(inputs["dataset_audit"].read_text(encoding="utf-8"))
    if audit.get("valid") is not True:
        raise ValueError("Dataset audit is not valid")
    leakage = audit["leakage_audit"]
    if (
        leakage["held_out_test_boundary_rows"] != 0
        or leakage["train_development_task_overlap"] != []
        or leakage["duplicate_boundary_ids"] != 0
    ):
        raise ValueError("Dataset leakage audit failed")
    return manifest, inputs


def _thresholds(spec: dict[str, Any]) -> tuple[float, ...]:
    start = Decimal(str(spec["start"]))
    stop = Decimal(str(spec["stop"]))
    step = Decimal(str(spec["step"]))
    values: list[float] = []
    value = start
    while value <= stop:
        values.append(float(value))
        value += step
    return tuple(values)


def _run_seed(
    manifest_path: Path,
    manifest: dict[str, Any],
    inputs: dict[str, Path],
    seed: int,
    device: str | None,
) -> dict[str, Any]:
    allowed = [int(value) for value in manifest["optimization"]["seeds"]]
    if seed not in allowed:
        raise ValueError(f"Seed {seed} is not frozen in {allowed}")
    output_root = _resolve(manifest["outputs"]["root"])
    run_dir = output_root / manifest["recipe"]["id"] / f"seed_{seed}"
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing seed output: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)

    optimization = manifest["optimization"]
    selection = manifest["development_selection"]
    recipe = manifest["recipe"]
    checkpoint = run_dir / "btr_v3d.pt"
    metrics = run_dir / "training_metrics.json"
    result = train_btr_net(
        data_csv=None,
        train_data_csv=inputs["train_dataset"],
        development_data_csv=inputs["development_dataset"],
        output_path=checkpoint,
        metrics_path=metrics,
        epochs=int(optimization["epochs"]),
        lr=float(optimization["lr"]),
        batch_size=int(optimization["batch_size"]),
        seed=seed,
        split_seed=0,
        train_fraction=1.0,
        split_mode="task",
        selection_metric=selection["checkpoint_selection_metric"],
        source_filter="all",
        sampling_mode=recipe["sampling_mode"],
        normalization_basis=recipe["normalization_basis"],
        class_weight_basis=recipe["class_weight_basis"],
        threshold_values=_thresholds(selection["gate_threshold_grid"]),
        threshold_selection_metric=selection["gate_threshold_selection_metric"],
        device=str(device or optimization["device"]),
    )
    record = {
        "schema_version": 1,
        "valid": True,
        "manifest": str(manifest_path.relative_to(PROJECT_ROOT)),
        "manifest_sha256": _sha256(manifest_path),
        "seed": seed,
        "checkpoint": str(checkpoint.relative_to(PROJECT_ROOT)),
        "checkpoint_sha256": _sha256(checkpoint),
        "metrics": str(metrics.relative_to(PROJECT_ROOT)),
        "metrics_sha256": _sha256(metrics),
        "best_metrics": result["best_metrics"],
        "development_report": result["development_report"],
    }
    record_path = run_dir / "run_record.json"
    record_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(json.dumps(record, indent=2, sort_keys=True))
    return record


def _finalize(manifest_path: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    output_root = _resolve(manifest["outputs"]["root"])
    selection_path = output_root / manifest["outputs"]["selection"]
    if selection_path.exists():
        raise FileExistsError(f"Refusing to overwrite selection: {selection_path}")
    candidates: list[dict[str, Any]] = []
    for seed in manifest["optimization"]["seeds"]:
        run_dir = output_root / manifest["recipe"]["id"] / f"seed_{int(seed)}"
        record_path = run_dir / "run_record.json"
        record = json.loads(record_path.read_text(encoding="utf-8"))
        checkpoint = _resolve(record["checkpoint"])
        metrics_path = _resolve(record["metrics"])
        if _sha256(checkpoint) != record["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint hash mismatch for seed {seed}")
        if _sha256(metrics_path) != record["metrics_sha256"]:
            raise ValueError(f"Metrics hash mismatch for seed {seed}")
        report = record["development_report"]
        candidates.append(
            {
                "seed": int(seed),
                "checkpoint": record["checkpoint"],
                "checkpoint_sha256": record["checkpoint_sha256"],
                "metrics": record["metrics"],
                "metrics_sha256": record["metrics_sha256"],
                "best_epoch": int(record["best_metrics"]["epoch"]),
                "macro_source_auc_gate": float(
                    record["best_metrics"]["selection_score"]
                ),
                "selected_gate_threshold": float(
                    report["selected_gate_threshold"]
                ),
                "macro_source_f1": float(report["threshold_selection_score"]),
                "overall_trigger_rate": float(report["overall"]["trigger_rate"]),
                "overall_precision": float(report["overall"]["precision"]),
                "overall_recall": float(report["overall"]["recall"]),
                "overall_f1": float(report["overall"]["f1"]),
            }
        )
    selected = max(
        candidates,
        key=lambda row: (
            row["macro_source_auc_gate"],
            row["macro_source_f1"],
            -row["overall_trigger_rate"],
            row["selected_gate_threshold"],
            -row["seed"],
        ),
    )
    result = {
        "schema_version": 1,
        "valid": True,
        "selection_locked_before_held_out_test": True,
        "manifest": str(manifest_path.relative_to(PROJECT_ROOT)),
        "manifest_sha256": _sha256(manifest_path),
        "selection_rule": manifest["development_selection"],
        "candidates": candidates,
        "selected": selected,
    }
    selection_path.parent.mkdir(parents=True, exist_ok=True)
    selection_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--finalize-only", action="store_true")
    args = parser.parse_args()
    if args.finalize_only == (args.seed is not None):
        parser.error("Pass exactly one of --seed or --finalize-only")
    manifest_path = args.manifest.resolve()
    manifest, inputs = _load_manifest(manifest_path)
    if args.finalize_only:
        _finalize(manifest_path, manifest)
    else:
        assert args.seed is not None
        _run_seed(manifest_path, manifest, inputs, args.seed, args.device)


if __name__ == "__main__":
    main()
