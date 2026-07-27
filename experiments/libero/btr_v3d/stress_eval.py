#!/usr/bin/env python3
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, TypeVar

# Rendering changes the policy's pixel observations enough to alter closed-loop
# outcomes.  The legacy local reproduction CSVs were generated with EGL, so
# formal evaluation defaults to that backend and records it in provenance.
# This must run before importing LIBERO / robosuite / OpenGL.
_RENDERER = os.environ.get("MUJOCO_GL", "egl").strip().lower()
if _RENDERER not in {"egl", "osmesa"}:
    raise RuntimeError(
        "stress_eval supports reproducible headless renderers only; set "
        "MUJOCO_GL=egl (paper/local reference) or MUJOCO_GL=osmesa."
    )
os.environ["MUJOCO_GL"] = _RENDERER
_OPENGL_PLATFORM = os.environ.get("PYOPENGL_PLATFORM", _RENDERER).strip().lower()
if _OPENGL_PLATFORM != _RENDERER:
    raise RuntimeError(
        "MUJOCO_GL and PYOPENGL_PLATFORM must select the same backend, got "
        f"{_RENDERER!r} and {_OPENGL_PLATFORM!r}."
    )
os.environ["PYOPENGL_PLATFORM"] = _OPENGL_PLATFORM

import hydra
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
LIBERO_EXPERIMENT_ROOT = PROJECT_ROOT / "experiments/libero"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(LIBERO_EXPERIMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(LIBERO_EXPERIMENT_ROOT))

from experiments.libero.fastwam_baseline.eval_libero_single import (  # noqa: E402
    _load_cached_text_context,
    _load_model_checkpoint,
    _mixed_precision_to_model_dtype,
    _predict_action_chunk,
    _resolve_dataset_stats_path,
    _resolve_eval_device,
    _get_max_steps,
)
from experiments.libero.fastwam_baseline.libero_utils import (  # noqa: E402
    LIBERO_ENV_RESOLUTION,
    activate_offscreen_render_context,
    configure_offscreen_renderer_samples,
    get_libero_dummy_action,
    get_libero_env,
)
from experiments.libero.btr_v3d.paired_eval_runtime_binding import (  # noqa: E402
    verify_preregistered_runtime_identity,
)
from fastwam.btr_net import (  # noqa: E402
    BTR_BLEND_STEPS,
    BTR_GATE_THRESH,
    BTR_GRIPPER_INDEX,
    BTR_GRIPPER_SAFETY,
    boundary_features_np,
    load_btr_net,
    naive_blend,
)
from fastwam.btr_deployment import correct_chunk_np  # noqa: E402
from fastwam.datasets.lerobot.processors.fastwam_processor import FastWAMProcessor  # noqa: E402
from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT  # noqa: E402
from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json  # noqa: E402
from fastwam.utils.pytorch_utils import set_global_seed  # noqa: E402
from libero.libero import benchmark  # noqa: E402


SUPPORTED_METHODS = {
    "none",
    "naive_b5",
    "btr",
}
ENV_LIFECYCLE = {
    "instance_scope": "method_trial",
    "fresh_instance_per_method_trial": True,
    "close_after_rollout": True,
}
FORMAL_OFFSCREEN_SAMPLES = 2
_EpisodeResult = TypeVar("_EpisodeResult")
TRIAL_COLUMNS = (
    "suite",
    "task",
    "trial",
    "method",
    "success",
    "ep_len",
    "replan",
    "obs_jitter",
    "renderer_offscreen_samples",
    "seed",
    "env_seed",
    "initial_state_hash",
    "initial_obs_hash",
    "plan0_raw_obs_hash",
    "plan0_model_obs_hash",
    "plan0_policy_image_hash",
    "plan0_policy_proprio_hash",
    "plan0_model_input_hash",
    "plan0_raw_chunk_hash",
    "action_prefix_hash",
)
BOUNDARY_COLUMNS = (
    "suite",
    "task",
    "trial",
    "method",
    "bound_idx",
    "jump",
    "raw_jump",
    "jerk",
    "dirconf",
    "gtrans",
    "gripper_jump",
    "ijerk",
    "cos",
    "p_harmful",
    "p_intentional",
    "base_gate",
    "gate",
    "repair_strength",
    "repaired",
    "preserved_by_gripper_safety",
    "adapted_jump",
    "model_obs_hash",
    "prev_action_hash",
    "raw_chunk_hash",
    "adapted_chunk_hash",
    "action_prefix_hash",
    "ep_success",
    "ep_len",
    "replan",
    "obs_jitter",
    "source",
)


def _array_sha256(value: Any) -> str:
    """Hash an array together with its dtype and shape.

    Evaluation traces use hashes instead of serializing observations/actions so
    paired runs can identify the first divergent boundary without creating a
    large, privacy-sensitive artifact.
    """

    digest = hashlib.sha256()
    if torch.is_tensor(value):
        tensor = value.detach().to(device="cpu").contiguous()
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(tensor.view(torch.uint8).numpy().tobytes(order="C"))
    else:
        array = np.ascontiguousarray(np.asarray(value))
        digest.update(str(array.dtype).encode("utf-8"))
        digest.update(str(tuple(array.shape)).encode("utf-8"))
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _named_arrays_sha256(**values: Any) -> str:
    """Bind named tensor/array hashes into one unambiguous model-input hash."""

    digest = hashlib.sha256()
    for name in sorted(values):
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(_array_sha256(values[name]).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


def _observation_sha256(obs: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    for key in sorted(obs):
        try:
            array = np.ascontiguousarray(np.asarray(obs[key]))
        except Exception:
            continue
        if array.dtype.hasobject:
            continue
        digest.update(key.encode("utf-8"))
        digest.update(str(array.dtype).encode("utf-8"))
        digest.update(str(tuple(array.shape)).encode("utf-8"))
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _portable_path(path: str | Path) -> str:
    resolved = Path(path).expanduser().resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def _git_state() -> dict[str, Any]:
    def run(*args: str) -> str | None:
        try:
            completed = subprocess.run(
                ["git", *args],
                cwd=PROJECT_ROOT,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
        except (OSError, subprocess.CalledProcessError):
            return None
        return completed.stdout.strip()

    status = run("status", "--porcelain")
    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": None if status is None else bool(status),
    }


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _configure_deterministic_eval(seed: int) -> dict[str, Any]:
    """Seed before model construction and request deterministic CUDA kernels."""

    enabled = os.environ.get("FASTWAM_DETERMINISTIC_EVAL", "1").strip().lower() not in {
        "0",
        "false",
        "no",
    }
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    set_global_seed(int(seed), get_worker_init_fn=False)
    if enabled:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        # Formal evaluation must stop at the first unsupported nondeterministic
        # CUDA operation.  Warning-only mode can silently admit a numerically
        # different action prefix and invalidate a paired comparison.
        torch.use_deterministic_algorithms(True, warn_only=False)
    return {
        "enabled": enabled,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "warn_only": bool(torch.is_deterministic_algorithms_warn_only_enabled()),
    }


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return int(default)
    return int(value)


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return float(default)
    return float(value)


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return bool(default)
    key = value.strip().lower()
    if key in {"1", "true", "yes", "on"}:
        return True
    if key in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean, got {value!r}")


def _env_list(name: str, default: str) -> list[str]:
    value = os.environ.get(name, default)
    return [item.strip() for item in value.split(",") if item.strip()]


def _env_int_list(name: str) -> list[int] | None:
    items = _env_list(name, "")
    if not items:
        return None
    return [int(item) for item in items]


def _load_preregistration(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid preregistration JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Preregistration must be a JSON object: {path}")
    return payload


def _require_formal_env_lifecycle(preregistration: dict[str, Any]) -> None:
    observed = preregistration.get("environment", {}).get("env_lifecycle")
    if observed != ENV_LIFECYCLE:
        raise ValueError(
            "Formal stress evaluation requires a fresh simulator instance for every "
            "method/trial and explicit closure after each rollout. Expected "
            f"environment.env_lifecycle={ENV_LIFECYCLE!r}, got {observed!r}."
        )


def _require_formal_renderer_contract(
    preregistration: dict[str, Any],
    effective_offscreen_samples: int | None,
) -> int:
    acceptance = preregistration.get("acceptance", {})
    if acceptance.get("renderer_stability_required") is not True:
        raise ValueError(
            "Formal P3 evaluation requires acceptance.renderer_stability_required=true."
        )
    observed = preregistration.get("environment", {}).get("offscreen_samples")
    if type(observed) is not int or observed != FORMAL_OFFSCREEN_SAMPLES:
        raise ValueError(
            "Formal P3 evaluation requires environment.offscreen_samples="
            f"{FORMAL_OFFSCREEN_SAMPLES}, got {observed!r}."
        )
    if effective_offscreen_samples != observed:
        raise ValueError(
            "OFFSCREEN_SAMPLES does not match the preregistered renderer contract: "
            f"effective={effective_offscreen_samples!r} preregistered={observed!r}."
        )
    return observed


def _verify_formal_runtime_identity(
    preregistration: dict[str, Any],
    tasks: list[tuple[str, int]],
    cfg: DictConfig,
) -> dict[str, Any] | None:
    """Bind formal execution to tasks, text caches, and transitive runtime files."""
    required = (
        preregistration.get("acceptance", {}).get("runtime_identity_required")
        is True
    )
    if not required:
        return None
    cache_dir = cfg.EVALUATION.get("text_embedding_cache_dir")
    if cache_dir is None:
        raise ValueError(
            "runtime_identity_required needs EVALUATION.text_embedding_cache_dir"
        )
    context_length = int(cfg.data.train.context_len)
    return verify_preregistered_runtime_identity(
        preregistration,
        runtime_tasks=tasks,
        runtime_cache_dir=cache_dir,
        runtime_context_length=context_length,
        project_root=PROJECT_ROOT,
    )


def _close_episode_env(env: Any) -> None:
    close = getattr(env, "close", None)
    if not callable(close):
        raise TypeError(
            "Every stress-eval environment must expose close() so method/trial "
            "instances cannot leak simulator state."
        )
    close()


def _with_fresh_episode_env(
    *,
    task: Any,
    task_description: str,
    trial_seed: int,
    cfg: DictConfig,
    run_episode: Callable[[Any], _EpisodeResult],
) -> _EpisodeResult:
    """Create exactly one method/trial environment and always close it."""

    set_global_seed(int(trial_seed), get_worker_init_fn=False)
    cfg.seed = int(trial_seed)
    env = None
    try:
        env, observed_description = get_libero_env(
            task,
            LIBERO_ENV_RESOLUTION,
            int(trial_seed),
        )
        if str(observed_description) != str(task_description):
            raise RuntimeError(
                "LIBERO task description changed across fresh method/trial environments."
            )
        return run_episode(env)
    finally:
        if env is not None:
            _close_episode_env(env)


def _parse_methods() -> list[str]:
    methods = _env_list("METHODS", "none")
    invalid = [method for method in methods if method not in SUPPORTED_METHODS]
    if invalid:
        raise ValueError(f"Unsupported METHODS entries: {invalid}; expected {sorted(SUPPORTED_METHODS)}")
    return methods


def _expand_task_spec(task_text: str, cfg: DictConfig) -> list[tuple[str, int]]:
    benchmark_dict = benchmark.get_benchmark_dict()
    if not task_text.strip():
        return [(str(cfg.EVALUATION.task_suite_name), int(cfg.EVALUATION.task_id))]

    tasks: list[tuple[str, int]] = []
    for item in task_text.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"Invalid task spec {item!r}; expected suite:id or suite:start-end.")
        suite, spec = item.split(":", 1)
        suite = suite.strip()
        spec = spec.strip()
        if spec == "all":
            task_suite = benchmark_dict[suite]()
            ids = list(range(int(task_suite.n_tasks)))
        elif "-" in spec:
            start, end = spec.split("-", 1)
            ids = list(range(int(start), int(end) + 1))
        else:
            ids = [int(spec)]
        tasks.extend((suite, task_id) for task_id in ids)
    return tasks


def _shift_image(image: np.ndarray, dx: int, dy: int) -> np.ndarray:
    if dx == 0 and dy == 0:
        return image
    pad = max(abs(int(dx)), abs(int(dy)), 1)
    padded = np.pad(image, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    h, w = image.shape[:2]
    y0 = pad - int(dy)
    x0 = pad - int(dx)
    return np.ascontiguousarray(padded[y0 : y0 + h, x0 : x0 + w])


def _jitter_obs(obs: dict[str, Any], pixels: int, rng: np.random.RandomState) -> dict[str, Any]:
    if pixels <= 0:
        return obs
    jittered = dict(obs)
    for key in ("agentview_image", "robot0_eye_in_hand_image"):
        if key not in obs:
            continue
        dx = int(rng.randint(-pixels, pixels + 1))
        dy = int(rng.randint(-pixels, pixels + 1))
        jittered[key] = _shift_image(np.asarray(obs[key]), dx=dx, dy=dy)
    return jittered


def _feature_row(features: dict[str, float]) -> dict[str, float]:
    jump = float(features["jump"])
    jerk = float(features["jerk"])
    dirconf = float(features["dirconf"])
    gtrans = float(features["gtrans"])
    ijerk = float(features["ijerk"])
    cos = 1.0 - dirconf
    return {
        "jump": jump,
        "raw_jump": jump,
        "jerk": jerk,
        "dirconf": dirconf,
        "gtrans": gtrans,
        "gripper_jump": gtrans,
        "ijerk": ijerk,
        "cos": cos,
    }


def _adapt_chunk(
    method: str,
    raw_chunk: np.ndarray,
    prev_action: np.ndarray | None,
    btr_net: torch.nn.Module | None,
    gate_thresh: float,
) -> tuple[np.ndarray, dict[str, Any] | None]:
    if prev_action is None:
        return raw_chunk, None

    features = boundary_features_np(raw_chunk, prev_action, gripper_index=BTR_GRIPPER_INDEX)
    row: dict[str, Any] = _feature_row(features)
    row.update(
        {
            "p_harmful": "",
            "p_intentional": "",
            "base_gate": "",
            "gate": "",
            "repair_strength": 0.0,
            "repaired": 0,
            "preserved_by_gripper_safety": 0,
            "adapted_jump": float(features["jump"]),
        }
    )

    if method == "none":
        return raw_chunk, row

    if method == "naive_b5":
        adapted = naive_blend(
            raw_chunk,
            prev_action,
            blend_steps=BTR_BLEND_STEPS,
            gripper_index=BTR_GRIPPER_INDEX,
        )
        row.update(
            {
                "repair_strength": 1.0,
                "repaired": 1,
                "adapted_jump": float(np.linalg.norm(adapted[0] - prev_action)),
            }
        )
        return adapted.astype(raw_chunk.dtype, copy=False), row

    if method == "btr":
        if btr_net is None:
            raise ValueError(
                "METHODS includes btr but ADAPTER_CKPT/BTR checkpoint was not loaded."
            )
        corrected, info = correct_chunk_np(
            btr_net,
            raw_chunk,
            prev_action,
            gate_thresh=gate_thresh,
            gripper_safety_thresh=BTR_GRIPPER_SAFETY,
        )
        row.update(
            {
                "p_harmful": info.p_harmful,
                "p_intentional": info.p_intentional,
                "base_gate": info.gate,
                "gate": info.gate,
                "repair_strength": float(info.gate) if info.repaired else 0.0,
                "repaired": int(info.repaired),
                "preserved_by_gripper_safety": int(info.preserved_by_gripper_safety),
                "adapted_jump": float(np.linalg.norm(corrected[0] - prev_action)),
            }
        )
        return corrected.astype(raw_chunk.dtype, copy=False), row

    raise ValueError(f"Unsupported method: {method}")


def _run_episode(
    *,
    env,
    initial_state,
    task_context: torch.Tensor,
    task_context_mask: torch.Tensor,
    model: torch.nn.Module,
    processor: FastWAMProcessor,
    cfg: DictConfig,
    method: str,
    btr_net: torch.nn.Module | None,
    gate_thresh: float,
    replan_steps: int,
    obs_jitter: int,
    trial_seed: int,
    action_horizon: int,
    input_w: int,
    input_h: int,
    model_device: str,
    offscreen_samples: int | None = None,
) -> tuple[bool, int, list[dict[str, Any]], dict[str, Any]]:
    set_global_seed(trial_seed, get_worker_init_fn=False)
    cfg.seed = int(trial_seed)
    max_steps = _get_max_steps(str(cfg.EVALUATION.task_suite_name))
    num_steps_wait = int(cfg.EVALUATION.get("num_steps_wait", 30))
    jitter_rng = np.random.RandomState(10000 + trial_seed)

    # LIBERO explicitly notes that its RNG can affect object placement even
    # after applying a fixed initial state.  Re-seed for every method/trial so
    # paired methods do not inherit RNG state from the episode run before them.
    episode_initial_state = np.array(initial_state, copy=True)
    initial_state_hash = _array_sha256(episode_initial_state)
    env.seed(int(trial_seed))
    env.reset()
    renderer_offscreen_samples: int | None = None
    if offscreen_samples is not None:
        sample_configuration = configure_offscreen_renderer_samples(
            env, int(offscreen_samples)
        )
        renderer_offscreen_samples = int(sample_configuration["actual"])
        activate_offscreen_render_context(env)
    obs = env.set_init_state(episode_initial_state)
    initial_obs_hash = _observation_sha256(obs)
    pending_actions: list[list[float]] = []
    boundary_rows: list[dict[str, Any]] = []
    last_executed_action: np.ndarray | None = None
    bound_idx = 0
    plan_idx = 0
    plan0_trace: dict[str, str] | None = None
    done = False
    ep_len = 0
    action_prefix_digest = hashlib.sha256()
    for step_idx in range(max_steps + num_steps_wait):
        if step_idx < num_steps_wait:
            if renderer_offscreen_samples is not None:
                activate_offscreen_render_context(env)
            obs, _, done, _ = env.step(get_libero_dummy_action())
            ep_len = step_idx + 1
            if done:
                break
            continue

        if not pending_actions:
            raw_obs_hash = _observation_sha256(obs)
            model_obs = _jitter_obs(obs, pixels=obs_jitter, rng=jitter_rng)
            model_obs_hash = _observation_sha256(model_obs)
            prefix_hash = action_prefix_digest.hexdigest()
            processed_input_trace: dict[str, str] = {}

            def capture_plan0_input(
                policy_image: torch.Tensor,
                policy_proprio: torch.Tensor,
            ) -> None:
                processed_input_trace.update(
                    {
                        "plan0_policy_image_hash": _array_sha256(policy_image),
                        "plan0_policy_proprio_hash": _array_sha256(policy_proprio),
                        "plan0_model_input_hash": _named_arrays_sha256(
                            policy_image=policy_image,
                            policy_proprio=policy_proprio,
                            task_context=task_context,
                            task_context_mask=task_context_mask,
                        ),
                    }
                )

            raw_chunk, _, _ = _predict_action_chunk(
                obs=model_obs,
                task_context=task_context,
                task_context_mask=task_context_mask,
                model=model,
                processor=processor,
                cfg=cfg,
                action_horizon=action_horizon,
                input_w=input_w,
                input_h=input_h,
                model_device=model_device,
                input_trace_callback=capture_plan0_input if plan_idx == 0 else None,
                action_hidden_trace_callback=None,
            )
            if plan_idx == 0:
                required_trace_fields = {
                    "plan0_policy_image_hash",
                    "plan0_policy_proprio_hash",
                    "plan0_model_input_hash",
                }
                if set(processed_input_trace) != required_trace_fields:
                    raise RuntimeError(
                        "First policy plan did not expose the exact processed model input: "
                        f"observed={sorted(processed_input_trace)} "
                        f"expected={sorted(required_trace_fields)}"
                    )
                plan0_trace = {
                    "plan0_raw_obs_hash": raw_obs_hash,
                    "plan0_model_obs_hash": model_obs_hash,
                    **processed_input_trace,
                    "plan0_raw_chunk_hash": _array_sha256(raw_chunk),
                }
            plan_idx += 1
            adapted_chunk, boundary = _adapt_chunk(
                method=method,
                raw_chunk=raw_chunk,
                prev_action=last_executed_action,
                btr_net=btr_net,
                gate_thresh=gate_thresh,
            )
            if boundary is not None:
                boundary.update(
                    {
                        "model_obs_hash": model_obs_hash,
                        "prev_action_hash": _array_sha256(last_executed_action),
                        "raw_chunk_hash": _array_sha256(raw_chunk),
                        "adapted_chunk_hash": _array_sha256(adapted_chunk),
                        "action_prefix_hash": prefix_hash,
                    }
                )
                boundary["bound_idx"] = bound_idx
                boundary_rows.append(boundary)
                bound_idx += 1
            n_exec = min(int(replan_steps), int(adapted_chunk.shape[0]))
            pending_actions = adapted_chunk[:n_exec].tolist()

        action = np.asarray(pending_actions.pop(0), dtype=np.float32)
        if renderer_offscreen_samples is not None:
            activate_offscreen_render_context(env)
        obs, _, done, _ = env.step(action)
        action_prefix_digest.update(np.ascontiguousarray(action).tobytes(order="C"))
        last_executed_action = action.copy()
        ep_len = step_idx + 1
        if done:
            break

    if plan0_trace is None:
        raise RuntimeError(
            "Episode ended before the first policy plan; plan-0 pairing cannot be audited."
        )
    trace = {
        "env_seed": int(trial_seed),
        "renderer_offscreen_samples": renderer_offscreen_samples,
        "initial_state_hash": initial_state_hash,
        "initial_obs_hash": initial_obs_hash,
        **plan0_trace,
        "action_prefix_hash": action_prefix_digest.hexdigest(),
    }
    return bool(done), int(ep_len), boundary_rows, trace


def _write_rows(path: Path, fieldnames: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _open_incremental_writer(path: Path, fieldnames: tuple[str, ...]):
    path.parent.mkdir(parents=True, exist_ok=True)
    f = path.open("w", newline="", encoding="utf-8")
    writer = csv.DictWriter(f, fieldnames=list(fieldnames))
    writer.writeheader()
    f.flush()
    return f, writer


@hydra.main(version_base="1.3", config_path="../../../configs", config_name="sim_libero.yaml")
def main(cfg: DictConfig) -> None:
    if cfg.ckpt is None:
        raise ValueError("ckpt must be set.")

    methods = _parse_methods()
    trials = _env_int("TRIALS", int(cfg.EVALUATION.num_trials))
    trial_indices = _env_int_list("TRIAL_IDS")
    replan_steps = _env_int("REPLAN", int(cfg.EVALUATION.get("replan_steps", 10)))
    obs_jitter = _env_int("OBS_JITTER", 0)
    seed = _env_int("SEED", int(cfg.get("seed", 0) or 0))
    determinism = _configure_deterministic_eval(seed)
    gate_thresh = _env_float("BTR_GATE_THRESH", BTR_GATE_THRESH)
    offscreen_samples_text = os.environ.get("OFFSCREEN_SAMPLES", "").strip()
    offscreen_samples = (
        None if not offscreen_samples_text else int(offscreen_samples_text)
    )
    task_text = os.environ.get("TASKS", "")
    tasks = _expand_task_spec(task_text, cfg)

    output_dir = Path(
        os.path.expanduser(
            os.path.expandvars(os.environ.get("OUTPUT_DIR", str(cfg.EVALUATION.output_dir)))
        )
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    trial_path = output_dir / f"per_trial_r{replan_steps}_a0.0_o{obs_jitter}_i0.0.csv"
    boundary_path = output_dir / f"per_boundary_r{replan_steps}_a0.0_o{obs_jitter}_i0.0.csv"
    provenance_path = output_dir / "provenance.json"
    existing_outputs = [
        path for path in (trial_path, boundary_path, provenance_path) if path.exists()
    ]
    if existing_outputs and not _env_bool("OVERWRITE", False):
        raise FileExistsError(
            "Refusing to overwrite an existing stress-eval run: "
            f"{existing_outputs}. Choose a new OUTPUT_DIR or set OVERWRITE=1 explicitly."
        )

    formal_run = _env_bool("FORMAL_RUN", False)
    preregistration_text = os.environ.get("PREREGISTRATION_PATH", "").strip()
    if formal_run and not preregistration_text:
        raise ValueError("FORMAL_RUN=1 requires PREREGISTRATION_PATH=/path/to/manifest.")
    preregistration_path = (
        None
        if not preregistration_text
        else Path(os.path.expanduser(os.path.expandvars(preregistration_text))).resolve()
    )
    if preregistration_path is not None and not preregistration_path.is_file():
        raise FileNotFoundError(f"Missing preregistration manifest: {preregistration_path}")
    preregistration = (
        None
        if preregistration_path is None
        else _load_preregistration(preregistration_path)
    )
    if formal_run:
        assert preregistration is not None
        _require_formal_env_lifecycle(preregistration)
        offscreen_samples = _require_formal_renderer_contract(
            preregistration, offscreen_samples
        )
        runtime_identity_verification = _verify_formal_runtime_identity(
            preregistration, tasks, cfg
        )
    else:
        runtime_identity_verification = None

    btr_net = None
    if "btr" in methods:
        adapter_ckpt = os.environ.get("ADAPTER_CKPT", "")
        if adapter_ckpt.strip() == "":
            raise ValueError("METHODS includes a BTR method; set ADAPTER_CKPT=/path/to/btr_net_v3d.pt.")
        btr_net = load_btr_net(adapter_ckpt, map_location="cpu")

    model_device = _resolve_eval_device(cfg)
    if str(model_device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "EVALUATION.device resolves to CUDA, but no CUDA GPU is visible. "
            "Run closed-loop LIBERO reproduction on a GPU node or override EVALUATION.device=cpu "
            "only for non-performance debugging."
        )
    model_dtype = _mixed_precision_to_model_dtype(cfg.get("mixed_precision", "bf16"))
    model = instantiate(cfg.model, model_dtype=model_dtype, device=model_device)
    _load_model_checkpoint(model, str(cfg.ckpt))
    model = model.to(model_device).eval()

    dataset_stats_path = _resolve_dataset_stats_path(cfg)
    dataset_stats = load_dataset_stats_from_json(str(dataset_stats_path))
    processor: FastWAMProcessor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(dataset_stats)

    provenance = {
        "format": "fastwam.stress_eval.provenance.v1",
        "created_at_unix": time.time(),
        "command": list(sys.argv),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "mujoco": _package_version("mujoco"),
            "robosuite": _package_version("robosuite"),
            "hydra_core": _package_version("hydra-core"),
            "libero_path": _portable_path(Path(__import__("libero").__file__)),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "mujoco_gl": os.environ.get("MUJOCO_GL"),
            "mujoco_egl_device_id": os.environ.get("MUJOCO_EGL_DEVICE_ID"),
            "pyopengl_platform": os.environ.get("PYOPENGL_PLATFORM"),
        },
        "git": _git_state(),
        "determinism": determinism,
        "protocol": {
            "tasks": [list(item) for item in tasks],
            "methods": methods,
            "trials": int(trials),
            "trial_indices": trial_indices,
            "replan_steps": int(replan_steps),
            "obs_jitter": int(obs_jitter),
            "seed": int(seed),
            "gate_thresh": float(gate_thresh),
            "formal_run": bool(formal_run),
            "env_lifecycle": dict(ENV_LIFECYCLE),
            "offscreen_samples": offscreen_samples,
            "renderer_stability_required": bool(
                preregistration is not None
                and preregistration.get("acceptance", {}).get(
                    "renderer_stability_required"
                )
                is True
            ),
            "runtime_identity_required": bool(
                preregistration is not None
                and preregistration.get("acceptance", {}).get(
                    "runtime_identity_required"
                )
                is True
            ),
        },
        "artifacts": {
            "policy_checkpoint": {
                "path": _portable_path(str(cfg.ckpt)),
                "sha256": _file_sha256(str(cfg.ckpt)),
            },
            "dataset_stats": {
                "path": _portable_path(dataset_stats_path),
                "sha256": _file_sha256(dataset_stats_path),
            },
            "btr_checkpoint": None,
            "preregistration": (
                None
                if preregistration_path is None
                else {
                    "path": _portable_path(preregistration_path),
                    "sha256": _file_sha256(preregistration_path),
                }
            ),
            "runtime_code": {
                "stress_eval": {
                    "path": _portable_path(__file__),
                    "sha256": _file_sha256(Path(__file__).resolve()),
                },
                "btr_net": {
                    "path": _portable_path(SRC_ROOT / "fastwam/btr_net.py"),
                    "sha256": _file_sha256(SRC_ROOT / "fastwam/btr_net.py"),
                },
                "eval_libero_single": {
                    "path": _portable_path(
                        PROJECT_ROOT
                        / "experiments/libero/fastwam_baseline/eval_libero_single.py"
                    ),
                    "sha256": _file_sha256(
                        PROJECT_ROOT
                        / "experiments/libero/fastwam_baseline/eval_libero_single.py"
                    ),
                },
            },
            "runtime_identity": (
                None
                if runtime_identity_verification is None
                else dict(preregistration["artifacts"]["runtime_identity"])
            ),
        },
        "runtime_identity_verification": runtime_identity_verification,
        "config": OmegaConf.to_container(cfg, resolve=True),
    }
    adapter_ckpt = os.environ.get("ADAPTER_CKPT", "").strip()
    if adapter_ckpt:
        provenance["artifacts"]["btr_checkpoint"] = {
            "path": _portable_path(adapter_ckpt),
            "sha256": _file_sha256(adapter_ckpt),
        }
    provenance_path.write_text(
        json.dumps(provenance, indent=2, sort_keys=True), encoding="utf-8"
    )

    action_horizon_cfg = cfg.EVALUATION.get("action_horizon", None)
    action_horizon = int(cfg.data.train.num_frames) - 1 if action_horizon_cfg is None else int(action_horizon_cfg)
    video_size = cfg.data.train.get("video_size", [224, 224])
    input_h = int(video_size[0])
    input_w = int(video_size[1])

    benchmark_dict = benchmark.get_benchmark_dict()
    trial_file, trial_writer = _open_incremental_writer(trial_path, TRIAL_COLUMNS)
    boundary_file, boundary_writer = _open_incremental_writer(boundary_path, BOUNDARY_COLUMNS)
    trial_count = 0
    boundary_count = 0
    started = time.time()

    try:
        print(
            "[stress_eval] tasks={tasks} methods={methods} trials={trials} "
                "replan={replan} obs_jitter={jitter} output={output}".format(
                tasks=tasks,
                methods=methods,
                trials=trials,
                replan=replan_steps,
                jitter=obs_jitter,
                output=output_dir,
            ),
            flush=True,
        )

        for suite_name, task_id in tasks:
            cfg.EVALUATION.task_suite_name = suite_name
            cfg.EVALUATION.task_id = int(task_id)
            task_suite = benchmark_dict[suite_name]()
            task = task_suite.get_task(int(task_id))
            initial_states = list(task_suite.get_task_init_states(int(task_id)))
            trial_iter = list(range(trials)) if trial_indices is None else list(trial_indices)
            required_init_states = max(trial_iter) + 1 if trial_iter else 0
            while len(initial_states) < required_init_states:
                initial_states.extend(initial_states[: required_init_states - len(initial_states)])

            task_description = str(task.language)
            prompt = DEFAULT_PROMPT.format(task=task_description)
            task_context, task_context_mask = _load_cached_text_context(prompt, cfg)

            for trial in trial_iter:
                for method in methods:
                    trial_seed = seed + int(trial)
                    # Constructor-time RNG and hidden simulator state must be
                    # paired as well as reset-time state.  Recreate and close
                    # the environment for every method/trial so no rollout can
                    # inherit controller, renderer, task, or MuJoCo state from
                    # the method executed immediately before it.
                    success, ep_len, episode_boundaries, trace = _with_fresh_episode_env(
                        task=task,
                        task_description=task_description,
                        trial_seed=trial_seed,
                        cfg=cfg,
                        run_episode=lambda env: _run_episode(
                            env=env,
                            initial_state=initial_states[trial],
                            task_context=task_context,
                            task_context_mask=task_context_mask,
                            model=model,
                            processor=processor,
                            cfg=cfg,
                            method=method,
                            btr_net=btr_net,
                            gate_thresh=gate_thresh,
                            replan_steps=replan_steps,
                            obs_jitter=obs_jitter,
                            trial_seed=trial_seed,
                            action_horizon=action_horizon,
                            input_w=input_w,
                            input_h=input_h,
                            model_device=model_device,
                            offscreen_samples=offscreen_samples,
                        ),
                    )
                    trial_row = {
                        "suite": suite_name,
                        "task": int(task_id),
                        "trial": int(trial),
                        "method": method,
                        "success": int(success),
                        "ep_len": int(ep_len),
                        "replan": int(replan_steps),
                        "obs_jitter": int(obs_jitter),
                        "seed": int(trial_seed),
                        **trace,
                    }
                    trial_writer.writerow(trial_row)
                    trial_file.flush()
                    trial_count += 1
                    for boundary in episode_boundaries:
                        row = {
                            "suite": suite_name,
                            "task": int(task_id),
                            "trial": int(trial),
                            "method": method,
                            **boundary,
                            "ep_success": int(success),
                            "ep_len": int(ep_len),
                            "replan": int(replan_steps),
                            "obs_jitter": int(obs_jitter),
                            "source": "stress_outcome" if obs_jitter > 0 or replan_steps < 10 else "clean_outcome",
                        }
                        boundary_writer.writerow(row)
                        boundary_count += 1
                    boundary_file.flush()
                    print(
                        f"[stress_eval] {suite_name}:{task_id} trial={trial} "
                        f"method={method} success={int(success)} ep_len={ep_len} "
                        f"boundaries={len(episode_boundaries)}",
                        flush=True,
                    )

    finally:
        trial_file.close()
        boundary_file.close()

    print(
        f"[stress_eval] saved {trial_path} rows={trial_count}; "
        f"{boundary_path} rows={boundary_count}; elapsed={time.time() - started:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
