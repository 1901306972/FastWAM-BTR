#!/usr/bin/env python3
"""Evaluate the strict task-held-out BTR on LIBERO tasks 8-9."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[3]
for _root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

from experiments.libero.btr import artifact_utils as runtime  # noqa: E402
from experiments.libero.btr.evaluation_utils import (  # noqa: E402
    _boundary_summary,
    _stratified_success,
    audit_first_divergence,
    audit_pairing,
    exact_mcnemar_pvalue,
    paired_outcomes,
)
from fastwam.cbar.hashing import file_sha256  # noqa: E402
from fastwam.cbar.manifest import write_manifest_atomic  # noqa: E402


FORMAT = "fastwam.task-heldout-btr-closed-loop.v1"
METHODS = ("none", "btr")
SUITES = ("libero_10", "libero_goal", "libero_object", "libero_spatial")
TASK_IDS = (8, 9)
TRIAL_IDS = tuple(range(20))
BASE_SEED = 20280101
CONDITIONS = {
    "clean": {"replan": 10, "observation_jitter": 0},
    "stress": {"replan": 5, "observation_jitter": 8},
}
OFFSCREEN_SAMPLES = 2
TRAINING_SELECTION = PROJECT_ROOT / (
    "results/workshop_btr/libero_training/deployment_selection.json"
)
DATASET_AUDIT = PROJECT_ROOT / (
    "results/workshop_btr/libero_dataset/dataset_audit.json"
)
CANONICAL_ROOT = PROJECT_ROOT / (
    "results/workshop_btr/libero_baseline_controls"
)
OUTPUT_ROOT = PROJECT_ROOT / "results/workshop_btr/libero_evaluation"
PROTOCOL_PATH = OUTPUT_ROOT / "protocol_manifest.json"
REPORT_PATH = PROJECT_ROOT / "BTR_TASK_HELDOUT_8_9_EVALUATION_REPORT.md"
POLICY_CHECKPOINT = PROJECT_ROOT / "checkpoints/fastwam_release/libero_uncond_2cam224.pt"
DATASET_STATS = PROJECT_ROOT / (
    "checkpoints/fastwam_release/libero_uncond_2cam224_dataset_stats.json"
)
TEXT_CACHE = PROJECT_ROOT / "data/text_embeds_cache/libero"
PYTHON_BIN = Path(sys.executable)
RUNTIME_PATHS = (
    PROJECT_ROOT / "src/fastwam/models/wan22/fastwam.py",
    PROJECT_ROOT / "src/fastwam/btr_net.py",
    PROJECT_ROOT / "experiments/libero/fastwam_baseline/eval_libero_single.py",
    PROJECT_ROOT / "experiments/libero/btr/stress_eval.py",
    PROJECT_ROOT / "configs/sim_libero.yaml",
    PROJECT_ROOT / "configs/task/libero_uncond_2cam224_1e-4.yaml",
    Path(__file__).resolve(),
)


def _artifact(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return {
        "path": runtime.relative_path(resolved),
        "sha256": file_sha256(resolved),
        "size": resolved.stat().st_size,
    }


def _artifact_path(value: Mapping[str, Any]) -> Path:
    path = runtime.resolve_manifest_path(str(value["path"]))
    if not path.is_file() or path.stat().st_size != int(value["size"]):
        raise FileNotFoundError(path)
    if file_sha256(path) != str(value["sha256"]):
        raise ValueError(f"Artifact changed after protocol lock: {path}")
    return path


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No CSV rows: {path}")
    return rows


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _load_selection(path: Path) -> tuple[dict[str, Any], Path, float]:
    selection = json.loads(path.read_text(encoding="utf-8"))
    if (
        selection.get("valid") is not True
        or selection.get("selection_locked_before_held_out_test") is not True
    ):
        raise ValueError("Training selection is not locked before held-out evaluation")
    selected = selection["selected"]
    checkpoint = runtime.resolve_manifest_path(selected["checkpoint"])
    if not checkpoint.is_file():
        checkpoint = (
            path.parent
            / "coherent_source_episode"
            / f"seed_{int(selected['seed'])}"
            / "btr.pt"
        )
    if file_sha256(checkpoint) != selected["checkpoint_sha256"]:
        raise ValueError("Selected BTR checkpoint hash changed")
    threshold = float(selected["selected_gate_threshold"])
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Selected BTR gate threshold is invalid")
    return selection, checkpoint, threshold


def _validate_dataset_audit(path: Path) -> dict[str, Any]:
    audit = json.loads(path.read_text(encoding="utf-8"))
    leakage = audit["leakage_audit"]
    if (
        audit.get("valid") is not True
        or leakage["held_out_test_boundary_rows"] != 0
        or leakage["train_development_task_overlap"] != []
        or leakage["duplicate_boundary_ids"] != 0
    ):
        raise ValueError("Task-held-out dataset audit is invalid")
    train_ids = sorted({int(value[1]) for value in leakage["train_task_keys"]})
    development_ids = sorted(
        {int(value[1]) for value in leakage["development_task_keys"]}
    )
    if train_ids != list(range(6)) or development_ids != [6, 7]:
        raise ValueError("Dataset task partition changed")
    return audit


def prepare(
    training_selection: Path = TRAINING_SELECTION,
    output_root: Path = OUTPUT_ROOT,
) -> Path:
    output_root = output_root.resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"Refusing to overwrite protocol/output root: {output_root}")
    selection, checkpoint, threshold = _load_selection(training_selection.resolve())
    dataset_audit = _validate_dataset_audit(DATASET_AUDIT)

    controls: dict[str, Any] = {}
    shards: list[dict[str, Any]] = []
    for condition, settings in CONDITIONS.items():
        trial_path = CANONICAL_ROOT / condition / "per_trial.csv"
        boundary_path = CANONICAL_ROOT / condition / "per_boundary.csv"
        baseline_trials = [row for row in _read_csv(trial_path) if row["method"] == "none"]
        expected = {
            (suite, task, trial)
            for suite in SUITES
            for task in TASK_IDS
            for trial in TRIAL_IDS
        }
        observed = {
            (row["suite"], int(row["task"]), int(row["trial"]))
            for row in baseline_trials
        }
        if len(baseline_trials) != len(expected) or observed != expected:
            raise ValueError(f"Canonical baseline coverage mismatch: {condition}")
        controls[condition] = {
            "per_trial": _artifact(trial_path),
            "per_boundary": _artifact(boundary_path),
            "baseline_successes": sum(int(row["success"]) for row in baseline_trials),
            "baseline_episodes": len(baseline_trials),
        }
        for suite in SUITES:
            shards.append(
                {
                    "shard_id": f"{condition}:{suite}:tasks8-9:btr",
                    "condition": condition,
                    "suite": suite,
                    "task_ids": list(TASK_IDS),
                    "trial_ids": list(TRIAL_IDS),
                    "replan": int(settings["replan"]),
                    "observation_jitter": int(settings["observation_jitter"]),
                    "expected_rollouts": len(TASK_IDS) * len(TRIAL_IDS),
                    "output_directory": runtime.relative_path(
                        output_root / "raw" / condition / suite
                    ),
                }
            )

    manifest = {
        "format": FORMAT,
        "purpose": "Strict task-held-out BTR evaluation on LIBERO tasks 8-9",
        "claim_scope": (
            "The selected BTR saw tasks 0-5 for training and 6-7 for development; "
            "tasks 8-9 are absent from both. Existing paired Fast-WAM control rows are reused."
        ),
        "methods_run": ["btr"],
        "methods_analyzed": list(METHODS),
        "suites": list(SUITES),
        "train_task_ids": list(range(6)),
        "development_task_ids": [6, 7],
        "test_task_ids": list(TASK_IDS),
        "trial_ids": list(TRIAL_IDS),
        "base_seed": BASE_SEED,
        "episode_seeds": [BASE_SEED + value for value in TRIAL_IDS],
        "conditions": CONDITIONS,
        "gate_threshold": threshold,
        "blend_steps": 5,
        "gripper_safety_threshold": 0.3,
        "offscreen_samples": OFFSCREEN_SAMPLES,
        "single_checkpoint_for_all_conditions": True,
        "single_global_threshold_for_all_conditions": True,
        "task_caps": None,
        "condition_specific_models": False,
        "held_out_result_tuning_after_lock": False,
        "canonical_controls": controls,
        "shards": shards,
        "expected_new_rollouts": len(shards) * len(TASK_IDS) * len(TRIAL_IDS),
        "training_selection_receipt": {
            "selected_seed": int(selection["selected"]["seed"]),
            "best_epoch": int(selection["selected"]["best_epoch"]),
            "development_macro_source_auc_gate": float(
                selection["selected"]["macro_source_auc_gate"]
            ),
            "development_macro_source_f1": float(
                selection["selected"]["macro_source_f1"]
            ),
            "selected_gate_threshold": threshold,
        },
        "dataset_receipt": {
            "train_episodes": int(dataset_audit["reports"]["train"]["episodes"]),
            "development_episodes": int(
                dataset_audit["reports"]["development"]["episodes"]
            ),
            "held_out_test_boundary_rows": 0,
        },
        "artifacts": {
            "training_selection": _artifact(training_selection.resolve()),
            "dataset_audit": _artifact(DATASET_AUDIT),
            "btr_checkpoint": _artifact(checkpoint),
            "policy_checkpoint": _artifact(POLICY_CHECKPOINT),
            "dataset_stats": _artifact(DATASET_STATS),
            "runtime_files": {
                runtime.relative_path(path): _artifact(path) for path in RUNTIME_PATHS
            },
        },
        "known_limitation": (
            "Tasks 8-9 are model-held-out but their outcomes were observed in earlier local "
            "experiments, so this is not an untouched benchmark chosen before all prior experimentation."
        ),
        "manifest_self_hash_excluded": True,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    return write_manifest_atomic(output_root / "protocol_manifest.json", manifest)


def load_protocol(path: Path = PROTOCOL_PATH) -> dict[str, Any]:
    manifest = runtime.load_json(path.resolve())
    runtime.validate_self_hash(manifest, name="Task-held-out BTR protocol")
    if manifest.get("format") != FORMAT or manifest.get("methods_run") != ["btr"]:
        raise ValueError("Unexpected task-held-out BTR protocol")
    if (
        manifest.get("train_task_ids") != list(range(6))
        or manifest.get("development_task_ids") != [6, 7]
        or manifest.get("test_task_ids") != [8, 9]
    ):
        raise ValueError("Task-held-out partition changed")
    for name, artifact in manifest["artifacts"].items():
        if name == "runtime_files":
            for value in artifact.values():
                _artifact_path(value)
        else:
            _artifact_path(artifact)
    for condition in CONDITIONS:
        for name in ("per_trial", "per_boundary"):
            _artifact_path(manifest["canonical_controls"][condition][name])
    return manifest


def _shard(
    manifest: Mapping[str, Any], condition: str, suite: str
) -> Mapping[str, Any]:
    matches = [
        value
        for value in manifest["shards"]
        if value["condition"] == condition and value["suite"] == suite
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one shard for {condition}/{suite}")
    return matches[0]


def _output_paths(shard: Mapping[str, Any]) -> tuple[Path, Path, Path]:
    output = runtime.resolve_manifest_path(str(shard["output_directory"]))
    replan = int(shard["replan"])
    jitter = int(shard["observation_jitter"])
    return (
        output / f"per_trial_r{replan}_a0.0_o{jitter}_i0.0.csv",
        output / f"per_boundary_r{replan}_a0.0_o{jitter}_i0.0.csv",
        output / "provenance.json",
    )


def validate_shard(
    shard: Mapping[str, Any], manifest: Mapping[str, Any]
) -> dict[str, Any] | None:
    trial_path, boundary_path, provenance_path = _output_paths(shard)
    exists = [path.exists() for path in (trial_path, boundary_path, provenance_path)]
    if not any(exists):
        return None
    if not all(exists):
        raise ValueError(f"Partial shard output: {shard['shard_id']}")
    trials = _read_csv(trial_path)
    boundaries = _read_csv(boundary_path)
    expected = {
        (str(shard["suite"]), task, trial, "btr")
        for task in TASK_IDS
        for trial in TRIAL_IDS
    }
    observed = {
        (row["suite"], int(row["task"]), int(row["trial"]), row["method"])
        for row in trials
    }
    if observed != expected or len(trials) != len(expected):
        raise ValueError(f"Trial coverage mismatch: {shard['shard_id']}")
    if any(int(row["renderer_offscreen_samples"]) != OFFSCREEN_SAMPLES for row in trials):
        raise ValueError(f"Renderer sample mismatch: {shard['shard_id']}")

    provenance = runtime.load_json(provenance_path)
    protocol = provenance["protocol"]
    expected_protocol = {
        "methods": ["btr"],
        "tasks": [[str(shard["suite"]), task] for task in TASK_IDS],
        "trial_indices": list(TRIAL_IDS),
        "seed": int(manifest["base_seed"]),
        "replan_steps": int(shard["replan"]),
        "obs_jitter": int(shard["observation_jitter"]),
        "gate_thresh": float(manifest["gate_threshold"]),
        "offscreen_samples": int(manifest["offscreen_samples"]),
    }
    for field, expected_value in expected_protocol.items():
        if protocol.get(field) != expected_value:
            raise ValueError(
                f"{shard['shard_id']} protocol {field} changed: "
                f"{protocol.get(field)!r} != {expected_value!r}"
            )
    expected_artifacts = manifest["artifacts"]
    for name in ("policy_checkpoint", "dataset_stats", "btr_checkpoint"):
        if provenance["artifacts"][name]["sha256"] != expected_artifacts[name]["sha256"]:
            raise ValueError(f"{name} mismatch: {shard['shard_id']}")
    preregistration = provenance["artifacts"].get("preregistration")
    if preregistration is None or preregistration["sha256"] != file_sha256(PROTOCOL_PATH):
        raise ValueError(f"Protocol receipt mismatch: {shard['shard_id']}")
    return {
        "shard_id": shard["shard_id"],
        "trial_rows": len(trials),
        "boundary_rows": len(boundaries),
        "successes": sum(int(row["success"]) for row in trials),
        "episodes_with_repair": len(
            {
                (row["suite"], int(row["task"]), int(row["trial"]))
                for row in boundaries
                if int(row["repaired"]) == 1
            }
        ),
        "repairs": sum(int(row["repaired"]) for row in boundaries),
    }


def run_shard(
    *,
    manifest_path: Path,
    condition: str,
    suite: str,
    gpu: int,
    python_bin: Path = PYTHON_BIN,
) -> None:
    manifest = load_protocol(manifest_path)
    shard = _shard(manifest, condition, suite)
    receipt = validate_shard(shard, manifest)
    if receipt is not None:
        print(json.dumps({"already_complete": receipt}, sort_keys=True))
        return
    output = runtime.resolve_manifest_path(str(shard["output_directory"]))
    output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": str(gpu),
            "MUJOCO_EGL_DEVICE_ID": str(gpu),
            "MUJOCO_GL": "egl",
            "PYOPENGL_PLATFORM": "egl",
            "FASTWAM_DETERMINISTIC_EVAL": "1",
            "FORMAL_RUN": "0",
            "PREREGISTRATION_PATH": str(manifest_path.resolve()),
            "METHODS": "btr",
            "TASKS": ",".join(f"{suite}:{task}" for task in TASK_IDS),
            "TRIALS": str(len(TRIAL_IDS)),
            "TRIAL_IDS": ",".join(map(str, TRIAL_IDS)),
            "REPLAN": str(shard["replan"]),
            "OBS_JITTER": str(shard["observation_jitter"]),
            "SEED": str(manifest["base_seed"]),
            "OFFSCREEN_SAMPLES": str(manifest["offscreen_samples"]),
            "OUTPUT_DIR": str(output),
            "OVERWRITE": "0",
            "BTR_GATE_THRESH": str(manifest["gate_threshold"]),
            "ADAPTER_CKPT": str(_artifact_path(manifest["artifacts"]["btr_checkpoint"])),
            "NUMBA_CACHE_DIR": env.get("NUMBA_CACHE_DIR", "/tmp/fastwam_numba"),
            "MPLCONFIGDIR": env.get("MPLCONFIGDIR", "/tmp/fastwam_matplotlib"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
        }
    )
    command = [
        str(python_bin.resolve()),
        str(PROJECT_ROOT / "experiments/libero/btr/stress_eval.py"),
        "task=libero_uncond_2cam224_1e-4",
        f"ckpt={_artifact_path(manifest['artifacts']['policy_checkpoint'])}",
        "EVALUATION.dataset_stats_path="
        f"{_artifact_path(manifest['artifacts']['dataset_stats'])}",
        f"EVALUATION.text_embedding_cache_dir={TEXT_CACHE}",
        "EVALUATION.device=cuda",
        "EVALUATION.visualize_future_video=false",
        "EVALUATION.use_action_ensembler=false",
    ]
    with (output / "run.log").open("x", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        return_code = process.wait()
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)
    receipt = validate_shard(shard, manifest)
    if receipt is None:
        raise RuntimeError(f"Shard produced no output: {shard['shard_id']}")
    print(json.dumps(receipt, sort_keys=True))


def _condition_rows(
    manifest: Mapping[str, Any], condition: str
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, Any]]]:
    control_trials = [
        row
        for row in _read_csv(
            _artifact_path(manifest["canonical_controls"][condition]["per_trial"])
        )
        if row["method"] == "none"
    ]
    control_boundaries = [
        row
        for row in _read_csv(
            _artifact_path(manifest["canonical_controls"][condition]["per_boundary"])
        )
        if row["method"] == "none"
    ]
    btr_trials: list[dict[str, str]] = []
    btr_boundaries: list[dict[str, str]] = []
    receipts: list[dict[str, Any]] = []
    for suite in SUITES:
        shard = _shard(manifest, condition, suite)
        receipt = validate_shard(shard, manifest)
        if receipt is None:
            raise ValueError(f"Incomplete shard: {shard['shard_id']}")
        receipts.append(receipt)
        trial_path, boundary_path, _ = _output_paths(shard)
        btr_trials.extend(_read_csv(trial_path))
        btr_boundaries.extend(_read_csv(boundary_path))
    trials = control_trials + btr_trials
    boundaries = control_boundaries + btr_boundaries
    trials.sort(key=lambda row: (row["suite"], int(row["task"]), int(row["trial"]), row["method"]))
    boundaries.sort(
        key=lambda row: (
            row["suite"],
            int(row["task"]),
            int(row["trial"]),
            row["method"],
            int(row["bound_idx"]),
        )
    )
    return trials, boundaries, receipts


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


def analyze(manifest_path: Path = PROTOCOL_PATH) -> dict[str, Any]:
    manifest = load_protocol(manifest_path)
    conditions: dict[str, Any] = {}
    all_receipts: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        trials, boundaries, receipts = _condition_rows(manifest, condition)
        pairing = audit_pairing(trials, METHODS)
        comparison = paired_outcomes(trials, "none", "btr")
        comparison["four_cells"] = _four_cells(comparison)
        divergence = audit_first_divergence(
            boundaries,
            geometry_threshold=float(manifest["gate_threshold"]),
        )
        output = manifest_path.parent / "derived" / condition
        _write_csv(output / "paired_per_trial.csv", trials)
        _write_csv(output / "paired_per_boundary.csv", boundaries)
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
        all_receipts.extend(receipts)

    combined_cells = {
        name: sum(conditions[condition]["paired"]["four_cells"][name] for condition in CONDITIONS)
        for name in (
            "baseline_success_btr_success",
            "baseline_success_btr_failure",
            "baseline_failure_btr_success",
            "baseline_failure_btr_failure",
        )
    }
    destroyed = combined_cells["baseline_success_btr_failure"]
    rescued = combined_cells["baseline_failure_btr_success"]
    combined = {
        method: {
            "successes": sum(
                conditions[condition]["success"]["overall"][method]["successes"]
                for condition in CONDITIONS
            ),
            "episodes": 320,
        }
        for method in METHODS
    }
    for value in combined.values():
        value["success_rate"] = value["successes"] / value["episodes"]
    summary = {
        "format": "fastwam.task-heldout-btr-closed-loop-summary.v1",
        "protocol_manifest": _artifact(manifest_path),
        "methods": list(METHODS),
        "deployment": {
            "btr_checkpoint": dict(manifest["artifacts"]["btr_checkpoint"]),
            "gate_threshold": manifest["gate_threshold"],
            "blend_steps": manifest["blend_steps"],
            "gripper_safety_threshold": manifest["gripper_safety_threshold"],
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
            "untouched_benchmark_reason": manifest["known_limitation"],
        },
        "shard_receipts": all_receipts,
    }
    summary_path = manifest_path.parent / "derived" / "comparison_summary.json"
    write_manifest_atomic(summary_path, summary)

    lines = [
        "# Strict Task-Held-Out BTR Evaluation: LIBERO Tasks 8-9",
        "",
        "Train uses tasks 0-5, Development uses tasks 6-7, and this evaluation uses tasks 8-9.",
        "The Fast-WAM control is reused from the exact same task/trial/seed cohort.",
        "",
        "| Condition | Fast-WAM | Task-held-out BTR | Rescued | Destroyed | Net | McNemar p |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        result = conditions[condition]
        overall = result["success"]["overall"]
        paired = result["paired"]
        lines.append(
            f"| {condition} | {_format_rate(overall['none'])} | {_format_rate(overall['btr'])} | "
            f"{paired['rescued']} | {paired['destroyed']} | {paired['net_gain']:+d} | "
            f"{paired['exact_mcnemar_pvalue']:.6g} |"
        )
    lines.extend(["", "## Per Suite", ""])
    for condition in CONDITIONS:
        lines.extend(
            [
                f"### {condition.title()}",
                "",
                "| Suite | Fast-WAM | Task-held-out BTR |",
                "|---|---:|---:|",
            ]
        )
        for suite in SUITES:
            value = conditions[condition]["success"]["per_suite"][suite]
            lines.append(
                f"| {suite} | {_format_rate(value['none'])} | {_format_rate(value['btr'])} |"
            )
        lines.append("")
    lines.extend(
        [
            "## Interpretation",
            "",
            f"The deployed checkpoint is seed {manifest['training_selection_receipt']['selected_seed']} "
            f"at gate threshold {manifest['gate_threshold']:.2f}. One checkpoint and threshold are used "
            "for every suite and both conditions, without task caps.",
            "",
            "Tasks 8-9 are absent from BTR training and Development, but they were observed in earlier "
            "local experiments. This establishes model-level task holdout, not a historically untouched benchmark.",
            "",
        ]
    )
    if REPORT_PATH.exists():
        raise FileExistsError(f"Refusing to overwrite report: {REPORT_PATH}")
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def status(manifest_path: Path = PROTOCOL_PATH) -> dict[str, Any]:
    manifest = load_protocol(manifest_path)
    records: list[dict[str, Any]] = []
    for shard in manifest["shards"]:
        receipt = validate_shard(shard, manifest)
        records.append(
            {
                "shard_id": shard["shard_id"],
                "status": "complete" if receipt is not None else "pending",
                "receipt": receipt,
            }
        )
    result = {
        "complete": sum(record["status"] == "complete" for record in records),
        "total": len(records),
        "records": records,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--training-selection", type=Path, default=TRAINING_SELECTION)
    prepare_parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--manifest", type=Path, default=PROTOCOL_PATH)
    run_parser.add_argument("--condition", choices=tuple(CONDITIONS), required=True)
    run_parser.add_argument("--suite", choices=SUITES, required=True)
    run_parser.add_argument("--gpu", type=int, required=True)
    run_parser.add_argument("--python-bin", type=Path, default=PYTHON_BIN)
    status_parser = subparsers.add_parser("status")
    status_parser.add_argument("--manifest", type=Path, default=PROTOCOL_PATH)
    finalize_parser = subparsers.add_parser("finalize")
    finalize_parser.add_argument("--manifest", type=Path, default=PROTOCOL_PATH)
    args = parser.parse_args()
    if args.command == "prepare":
        print(prepare(args.training_selection, args.output_root))
    elif args.command == "run":
        run_shard(
            manifest_path=args.manifest,
            condition=args.condition,
            suite=args.suite,
            gpu=args.gpu,
            python_bin=args.python_bin,
        )
    elif args.command == "status":
        status(args.manifest)
    else:
        analyze(args.manifest)


if __name__ == "__main__":
    main()
