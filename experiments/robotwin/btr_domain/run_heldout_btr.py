#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TextIO


PROJECT_ROOT = Path(__file__).resolve().parents[3]
ROBOTWIN_ROOT = PROJECT_ROOT / "third_party" / "RoboTwin"
POLICY_CONFIG = Path("policy/fastwam_policy/deploy_policy.yml")
PYTHON = Path(sys.executable)
DEFAULT_PROTOCOL = Path(__file__).with_name("evaluation_protocol.json")
EPISODES = 20


def _resolve(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def _encoded(value: object) -> str:
    if value is None:
        return "None"
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, (int, float)):
        return str(value)
    return repr(str(value))


def _override_args(values: dict[str, object]) -> list[str]:
    result: list[str] = []
    for key, value in values.items():
        result.extend((f"--{key}", _encoded(value)))
    return result


def _runtime_env(gpu: int) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("DIFFSYNTH_MODEL_BASE_PATH", str(PROJECT_ROOT / "checkpoints"))
    env["VK_ICD_FILENAMES"] = "/etc/vulkan/icd.d/nvidia_icd.json"
    gpu_compiler = "/lib/x86_64-linux-gnu/libnvidia-gpucomp.so.595.80"
    previous_preload = env.get("LD_PRELOAD", "").strip()
    env["LD_PRELOAD"] = (
        f"{gpu_compiler}:{previous_preload}" if previous_preload else gpu_compiler
    )
    return env


def _available_gpu_ids(
    candidates: list[int], *, max_memory_mib: int, max_utilization: int
) -> set[int]:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    available: set[int] = set()
    for line in result.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 3:
            continue
        index, memory, utilization = (int(value) for value in fields)
        if index in candidates and memory <= max_memory_mib and utilization <= max_utilization:
            available.add(index)
    return available


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _read_trials(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _completed(
    task_root: Path,
    task: str,
    *,
    checkpoint: Path,
    threshold: float,
    feature_space: str,
) -> bool:
    trial_path = task_root / "per_trial.csv"
    boundary_path = task_root / "per_boundary.csv"
    result_path = task_root / "_result_random.txt"
    if not all(path.is_file() for path in (trial_path, boundary_path, result_path)):
        return False
    rows = _read_trials(trial_path)
    return (
        len(rows) == EPISODES
        and all(row.get("task") == task for row in rows)
        and all(row.get("method") == "btr" for row in rows)
        and all(row.get("task_config") == "demo_randomized" for row in rows)
        and all(row.get("replan_steps") == "24" for row in rows)
        and all(row.get("btr_feature_space") == feature_space for row in rows)
        and all(row.get("btr_trigger_mode") == "level" for row in rows)
        and all(abs(float(row["btr_gate_threshold"]) - threshold) < 1e-12 for row in rows)
        and all(
            (
                _resolve(row["btr_checkpoint"]) == checkpoint
                if _resolve(row["btr_checkpoint"]).is_file()
                else Path(row["btr_checkpoint"]).parent.name == checkpoint.parent.name
            )
            for row in rows
        )
    )


@dataclass
class Running:
    task: str
    gpu: int
    process: subprocess.Popen[str]
    log: TextIO
    log_path: Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument(
        "--evaluation-root",
        type=Path,
        default=None,
        help="Optional fresh output root for infrastructure-only retries.",
    )
    parser.add_argument("--gpu-ids", default="0,1,3,4")
    parser.add_argument("--startup-stagger-seconds", type=float, default=30.0)
    parser.add_argument("--max-existing-memory-mib", type=int, default=2000)
    parser.add_argument("--max-existing-utilization", type=int, default=10)
    args = parser.parse_args()

    protocol_path = args.protocol.resolve()
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    artifacts = protocol["artifacts"]
    tasks = list(protocol["partition"]["held_out_test_tasks"])
    feature_space = str(protocol["feature_space"])
    gpu_ids = [int(value) for value in args.gpu_ids.split(",") if value.strip()]
    if not gpu_ids or len(gpu_ids) != len(set(gpu_ids)):
        raise ValueError(f"Invalid GPU list: {args.gpu_ids!r}")

    training_root = _resolve(artifacts["training_root"])
    selection_path = training_root / "deployment_selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection.get("valid") is not True or selection.get(
        "selection_locked_before_held_out_test"
    ) is not True:
        raise ValueError("Deployment selection was not locked before held-out test")
    checkpoint = _resolve(selection["selected"]["checkpoint"])
    if not checkpoint.is_file():
        checkpoint = (
            _resolve(artifacts["candidate_training_root"])
            / "task_episode_balanced"
            / f"seed_{int(selection['selected']['seed'])}"
            / "btr.pt"
        )
    if _sha256(checkpoint) != selection["selected"]["checkpoint_sha256"]:
        raise ValueError("Selected checkpoint hash mismatch")
    threshold = float(selection["selected"]["selected_gate_threshold"])

    fastwam = _resolve(artifacts["fastwam_checkpoint"])
    stats = _resolve(artifacts["dataset_stats"])
    baseline_root = _resolve(artifacts["held_out_baseline_root"])
    seed_manifest_root = _resolve(artifacts["held_out_seed_manifest_root"])
    output_root = (
        args.evaluation_root.expanduser().resolve()
        if args.evaluation_root is not None
        else _resolve(artifacts["evaluation_root"])
    )
    log_root = output_root / "logs"
    launcher_root = output_root / "launcher"
    for path in (PYTHON, fastwam, stats, checkpoint, selection_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    baseline_files: dict[str, dict[str, str]] = {}
    seed_files: dict[str, dict[str, str]] = {}
    for task in tasks:
        baseline_path = baseline_root / task / "per_trial.csv"
        seed_path = seed_manifest_root / f"{task}.json"
        if len(_read_trials(baseline_path)) != EPISODES:
            raise ValueError(f"Incomplete held-out baseline: {baseline_path}")
        baseline_files[task] = {"path": _relative(baseline_path), "sha256": _sha256(baseline_path)}
        seed_files[task] = {"path": _relative(seed_path), "sha256": _sha256(seed_path)}
        task_root = output_root / task
        if task_root.exists() and not _completed(
            task_root,
            task,
            checkpoint=checkpoint,
            threshold=threshold,
            feature_space=feature_space,
        ):
            raise RuntimeError(f"Refusing to overwrite partial held-out result: {task_root}")

    output_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)
    launcher_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "protocol": _relative(protocol_path),
        "protocol_sha256": _sha256(protocol_path),
        "tasks": tasks,
        "episodes_per_task": EPISODES,
        "method": "btr",
        "task_config": "demo_randomized",
        "replan_steps": 24,
        "feature_space": feature_space,
        "trigger_mode": "level",
        "gate_threshold": threshold,
        "gripper_safety_threshold": 0.3,
        "evaluation_root": _relative(output_root),
        "gpu_ids": gpu_ids,
        "artifacts": {
            "fastwam": {"path": _relative(fastwam), "sha256": _sha256(fastwam)},
            "dataset_stats": {"path": _relative(stats), "sha256": _sha256(stats)},
            "btr": {"path": _relative(checkpoint), "sha256": _sha256(checkpoint)},
            "deployment_selection": {
                "path": _relative(selection_path),
                "sha256": _sha256(selection_path),
            },
            "held_out_baselines": baseline_files,
            "accepted_seed_manifests": seed_files,
        },
        "paired_by": [
            "task",
            "trial",
            "accepted_env_seed",
            "canonical_initial_observation_sha256",
            "instruction_sha256"
        ],
    }
    manifest_path = launcher_root / "provenance_manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        previous.pop("created_at", None)
        current = dict(manifest)
        current.pop("created_at", None)
        if previous != current:
            raise RuntimeError(f"Held-out provenance conflict: {manifest_path}")
    else:
        _write_json(manifest_path, manifest)

    pending = [
        task
        for task in tasks
        if not _completed(
            output_root / task,
            task,
            checkpoint=checkpoint,
            threshold=threshold,
            feature_space=feature_space,
        )
    ]
    completed = [task for task in tasks if task not in pending]
    running: dict[int, Running] = {}
    failures: list[dict[str, object]] = []
    last_launch_at: float | None = None

    def write_status() -> None:
        _write_json(
            launcher_root / "status.json",
            {
                "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "pending": pending,
                "running": {str(gpu): state.task for gpu, state in running.items()},
                "completed": completed,
                "failures": failures,
            },
        )

    def command(task: str) -> list[str]:
        values: dict[str, object] = {
            "task_name": task,
            "task_config": "demo_randomized",
            "ckpt_setting": str(fastwam),
            "seed": 0,
            "policy_name": "fastwam_policy",
            "instruction_type": "unseen",
            "eval_num_episodes": EPISODES,
            "sim_cfg_path": str(PROJECT_ROOT / "configs/sim_robotwin.yaml"),
            "sim_task": "robotwin_uncond_3cam_384_1e-4",
            "mixed_precision": "bf16",
            "device": "cuda",
            "text_encoder_device": "cpu",
            "dataset_stats_path": str(stats),
            "action_horizon": None,
            "replan_steps": 24,
            "num_inference_steps": 10,
            "sigma_shift": None,
            "text_cfg_scale": 1.0,
            "negative_prompt": "",
            "rand_device": "cpu",
            "tiled": False,
            "timing_enabled": False,
            "skip_get_obs_within_replan": True,
            "observation_jitter_pixels": 0,
            "eval_video_log": False,
            "boundary_method": "btr",
            "btr_checkpoint_path": str(checkpoint),
            "btr_gate_thresh": threshold,
            "btr_gripper_safety_thresh": 0.3,
            "btr_feature_space": feature_space,
            "btr_trigger_mode": "level",
            "accepted_seed_manifest_path": str(seed_manifest_root / f"{task}.json"),
            "eval_output_dir": str(output_root / task),
        }
        return [
            str(PYTHON),
            "-u",
            "script/eval_policy.py",
            "--config",
            str(POLICY_CONFIG),
            "--overrides",
            *_override_args(values),
        ]

    write_status()
    while pending or running:
        now = time.monotonic()
        available = _available_gpu_ids(
            gpu_ids,
            max_memory_mib=args.max_existing_memory_mib,
            max_utilization=args.max_existing_utilization,
        )
        for gpu in gpu_ids:
            if not pending or gpu in running or gpu not in available:
                continue
            if last_launch_at is not None and now - last_launch_at < args.startup_stagger_seconds:
                break
            task = pending.pop(0)
            task_root = output_root / task
            task_root.mkdir(parents=True, exist_ok=False)
            log_path = log_root / f"{task}.log"
            if log_path.exists():
                raise FileExistsError(log_path)
            log = log_path.open("x", encoding="utf-8")
            process = subprocess.Popen(
                command(task),
                cwd=ROBOTWIN_ROOT,
                env=_runtime_env(gpu),
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
            )
            running[gpu] = Running(task, gpu, process, log, log_path)
            last_launch_at = time.monotonic()
            now = last_launch_at
            print(f"Started held-out task={task} gpu={gpu}", flush=True)
            write_status()

        for gpu, state in list(running.items()):
            return_code = state.process.poll()
            if return_code is None:
                continue
            state.log.close()
            del running[gpu]
            if return_code == 0 and _completed(
                output_root / state.task,
                state.task,
                checkpoint=checkpoint,
                threshold=threshold,
                feature_space=feature_space,
            ):
                completed.append(state.task)
                print(f"Completed held-out task={state.task}", flush=True)
            else:
                failures.append(
                    {
                        "task": state.task,
                        "gpu": gpu,
                        "return_code": return_code,
                        "log": str(state.log_path),
                    }
                )
            write_status()
        if failures:
            for state in running.values():
                if state.process.poll() is None:
                    state.process.terminate()
            raise RuntimeError(f"Held-out BTR evaluation failed: {failures}")
        if pending or running:
            time.sleep(2)

    write_status()
    print(f"Held-out BTR evaluation complete: {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
