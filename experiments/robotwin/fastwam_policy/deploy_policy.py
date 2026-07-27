import logging
import hashlib
import json
import os
import sys
import time
import inspect
from collections import deque
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fastwam.datasets.lerobot.processors.fastwam_processor import FastWAMProcessor
from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from fastwam.btr_net import BTRNet, load_btr_net

from .btr_adapter import (
    BTR_LEVEL_TRIGGER_MODE,
    BTR_TRIGGER_MODES,
    ROBOTWIN_FEATURE_SPACES,
    adapt_dual_arm_chunk,
)

logger = logging.getLogger(__name__)


def _is_none_like(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in {"", "none", "null"}
    return False


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y"}:
            return True
        if lowered in {"0", "false", "no", "n"}:
            return False
    raise ValueError(f"Cannot parse bool value: {value}")


def _parse_optional_int(value: Any) -> Optional[int]:
    if _is_none_like(value):
        return None
    return int(value)


def _parse_optional_float(value: Any) -> Optional[float]:
    if _is_none_like(value):
        return None
    return float(value)


def _normalize_mixed_precision(mixed_precision: str) -> str:
    key = str(mixed_precision).strip().lower()
    if key not in {"no", "fp16", "bf16"}:
        raise ValueError(
            f"Unsupported mixed_precision: {mixed_precision}. "
            "Expected one of: ['no', 'fp16', 'bf16']."
        )
    return key


def _mixed_precision_to_model_dtype(mixed_precision: str) -> torch.dtype:
    precision = _normalize_mixed_precision(mixed_precision)
    if precision == "no":
        return torch.float32
    if precision == "fp16":
        return torch.float16
    return torch.bfloat16


def _resolve_sim_cfg_name(sim_cfg_path: Optional[str], sim_cfg_name: Optional[str]) -> str:
    configs_root = (PROJECT_ROOT / "configs").resolve()
    if not _is_none_like(sim_cfg_path):
        cfg_path = Path(str(sim_cfg_path)).expanduser().resolve()
        try:
            relative = cfg_path.relative_to(configs_root)
        except ValueError as exc:
            raise ValueError(
                f"`sim_cfg_path` must be under {configs_root}, got: {cfg_path}"
            ) from exc
        return relative.as_posix()

    if _is_none_like(sim_cfg_name):
        return "sim_robotwin.yaml"
    return str(sim_cfg_name)


def _compose_sim_cfg(
    sim_cfg_path: Optional[str],
    sim_cfg_name: Optional[str],
    sim_task: Optional[str],
) -> DictConfig:
    config_name = _resolve_sim_cfg_name(sim_cfg_path=sim_cfg_path, sim_cfg_name=sim_cfg_name)
    configs_root = (PROJECT_ROOT / "configs").resolve()
    overrides = []
    if not _is_none_like(sim_task):
        overrides.append(f"task={str(sim_task)}")

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()

    with initialize_config_dir(version_base="1.3", config_dir=str(configs_root)):
        cfg = compose(config_name=config_name, overrides=overrides)
    return cfg


def _resolve_dataset_stats_path(dataset_stats_path: Optional[str]) -> Path:
    if _is_none_like(dataset_stats_path):
        raise FileNotFoundError(
            "`dataset_stats_path` is required. "
            "Please pass it from eval entrypoint overrides."
        )
    resolved = Path(str(dataset_stats_path)).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Dataset stats path not found: {resolved}")
    return resolved


def _resize_rgb(image: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    pil_image = Image.fromarray(image.astype(np.uint8), mode="RGB")
    resized = pil_image.resize(size_wh, resample=Image.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


ROBOTWIN_CAMERA_NAMES = ("head_camera", "left_camera", "right_camera")


def _shift_rgb_image(image: np.ndarray, *, dx: int, dy: int) -> np.ndarray:
    """Translate one RGB observation using edge padding, as in LIBERO stress."""

    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"Expected HWC RGB image, got {array.shape}")
    if int(dx) == 0 and int(dy) == 0:
        return array
    pad = max(abs(int(dx)), abs(int(dy)), 1)
    padded = np.pad(array, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    height, width = array.shape[:2]
    y0 = pad - int(dy)
    x0 = pad - int(dx)
    return np.ascontiguousarray(padded[y0 : y0 + height, x0 : x0 + width])


def _sha256_json(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class WorldActionRobotWinPolicy:
    def __init__(
        self,
        model_cfg: DictConfig,
        processor_cfg: DictConfig,
        checkpoint_path: str,
        dataset_stats_path: Path,
        device: str,
        text_encoder_device: str,
        model_dtype: torch.dtype,
        action_horizon: int,
        replan_steps: int,
        num_inference_steps: int,
        sigma_shift: Optional[float],
        seed: Optional[int],
        text_cfg_scale: float,
        negative_prompt: str,
        rand_device: str,
        tiled: bool,
        timing_enabled: bool,
        num_video_frames: int,
        boundary_method: str = "none",
        btr_checkpoint_path: Optional[Path] = None,
        btr_gate_thresh: float = 0.33,
        btr_gripper_safety_thresh: float = 0.3,
        btr_feature_space: str = "robotwin_joint",
        btr_trigger_mode: str = BTR_LEVEL_TRIGGER_MODE,
        observation_jitter_pixels: int = 0,
        left_arm_dim: int = 6,
        right_arm_dim: int = 6,
    ) -> None:
        model_cfg_copy = OmegaConf.create(OmegaConf.to_container(model_cfg, resolve=True))
        model_cfg_copy.load_text_encoder = True

        self.device = torch.device(device)
        self.text_encoder_device = torch.device(text_encoder_device)
        offload_text_encoder = self.text_encoder_device.type == "cpu" and self.device.type == "cuda"
        model_init_device = "cpu" if offload_text_encoder else device

        self.model = instantiate(
            model_cfg_copy,
            model_dtype=model_dtype,
            device=model_init_device,
        )
        self.model.load_checkpoint(checkpoint_path)
        if offload_text_encoder:
            text_encoder = self.model.text_encoder
            if text_encoder is None:
                raise RuntimeError("Text encoder offload requested, but the model has no text encoder.")
            self.model.text_encoder = None
            self.model = self.model.to(device).eval()
            self.model.text_encoder = text_encoder.to(self.text_encoder_device).eval()
            self.model.device = self.device
        else:
            self.model = self.model.to(device).eval()

        self.processor: FastWAMProcessor = instantiate(processor_cfg).eval()
        dataset_stats = load_dataset_stats_from_json(str(dataset_stats_path))
        self.processor.set_normalizer_from_stats(dataset_stats)

        self.action_horizon = int(action_horizon)
        self.replan_steps = int(max(1, min(replan_steps, action_horizon)))
        self.num_inference_steps = int(num_inference_steps)
        self.sigma_shift = sigma_shift
        self.seed = seed
        self.text_cfg_scale = float(text_cfg_scale)
        self.negative_prompt = str(negative_prompt)
        self.rand_device = str(rand_device)
        self.tiled = bool(tiled)
        self.timing_enabled = bool(timing_enabled)
        self._num_video_frames = int(num_video_frames)
        self._prompt_context_cache: Dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

        self.boundary_method = str(boundary_method).strip().lower()
        if self.boundary_method not in {"none", "btr"}:
            raise ValueError(
                f"Unsupported boundary_method={boundary_method!r}; expected 'none' or 'btr'."
            )
        self.left_arm_dim = int(left_arm_dim)
        self.right_arm_dim = int(right_arm_dim)
        if self.left_arm_dim != 6 or self.right_arm_dim != 6:
            raise ValueError(
                "The BTR RoboTwin reconstruction expects 6 joints plus one gripper "
                f"per arm, got left={self.left_arm_dim}, right={self.right_arm_dim}."
            )
        self.btr_gate_thresh = float(btr_gate_thresh)
        self.btr_gripper_safety_thresh = float(btr_gripper_safety_thresh)
        self.btr_feature_space = str(btr_feature_space).strip().lower()
        if self.btr_feature_space not in ROBOTWIN_FEATURE_SPACES:
            raise ValueError(
                f"Unsupported btr_feature_space={btr_feature_space!r}; "
                f"expected one of {ROBOTWIN_FEATURE_SPACES}."
            )
        self.btr_trigger_mode = str(btr_trigger_mode).strip().lower()
        if self.btr_trigger_mode not in BTR_TRIGGER_MODES:
            raise ValueError(
                f"Unsupported btr_trigger_mode={btr_trigger_mode!r}; "
                f"expected one of {BTR_TRIGGER_MODES}."
            )
        self.observation_jitter_pixels = int(observation_jitter_pixels)
        if self.observation_jitter_pixels < 0:
            raise ValueError(
                "observation_jitter_pixels must be non-negative, got "
                f"{self.observation_jitter_pixels}"
            )
        self._observation_jitter_seed: int | None = None
        self._observation_jitter_rng: np.random.RandomState | None = None
        self._observation_jitter_trace: list[dict[str, int]] = []
        self._current_observation_jitter: dict[str, int] | None = None
        self.btr_checkpoint_path = (
            Path(btr_checkpoint_path).expanduser().resolve()
            if btr_checkpoint_path is not None
            else None
        )
        self.btr_net: BTRNet | None = None
        if self.boundary_method == "btr":
            if self.btr_checkpoint_path is None or not self.btr_checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"BTR checkpoint is required for method='btr': {self.btr_checkpoint_path}"
                )
            self.btr_net = load_btr_net(self.btr_checkpoint_path, map_location="cpu").eval()
        elif self.btr_checkpoint_path is not None:
            raise ValueError("A BTR checkpoint was supplied while boundary_method='none'.")

        self.pending_actions: deque[np.ndarray] = deque()
        self.previous_executed_action: np.ndarray | None = None
        self.last_executed_action: np.ndarray | None = None
        self._episode_boundary_records: list[dict[str, Any]] = []
        self._btr_trigger_state = {arm: False for arm in ("left", "right")}
        self._plan_index = 0
        self.episode_count = 0
        self.step_count = 0
        self._timing_rollout = {"infer_s": 0.0, "sim_s": 0.0}

        logger.info(
            "Initialized WorldActionRobotWinPolicy | ckpt=%s | stats=%s | horizon=%d | "
            "replan=%d | text_encoder_device=%s | boundary_method=%s | btr_ckpt=%s | "
            "btr_threshold=%.3f | btr_feature_space=%s | btr_trigger_mode=%s | "
            "observation_jitter_pixels=%d",
            checkpoint_path,
            dataset_stats_path,
            self.action_horizon,
            self.replan_steps,
            self.text_encoder_device,
            self.boundary_method,
            self.btr_checkpoint_path,
            self.btr_gate_thresh,
            self.btr_feature_space,
            self.btr_trigger_mode,
            self.observation_jitter_pixels,
        )

    def configure_episode_observation_jitter(self, seed: int) -> None:
        """Start the trial-local jitter stream after the policy episode reset."""

        self._observation_jitter_seed = int(seed)
        self._observation_jitter_rng = np.random.RandomState(self._observation_jitter_seed)
        self._observation_jitter_trace.clear()
        self._current_observation_jitter = None

    def _jitter_robotwin_observation(
        self, observation: Dict[str, Any]
    ) -> tuple[dict[str, np.ndarray], dict[str, int]]:
        if self._observation_jitter_rng is None or self._observation_jitter_seed is None:
            raise RuntimeError(
                "Episode observation-jitter stream was not configured before inference"
            )

        obs_data = observation["observation"]
        shifts: dict[str, int] = {"plan_index": int(self._plan_index)}
        images: dict[str, np.ndarray] = {}
        for camera_name in ROBOTWIN_CAMERA_NAMES:
            if self.observation_jitter_pixels > 0:
                dx = int(
                    self._observation_jitter_rng.randint(
                        -self.observation_jitter_pixels,
                        self.observation_jitter_pixels + 1,
                    )
                )
                dy = int(
                    self._observation_jitter_rng.randint(
                        -self.observation_jitter_pixels,
                        self.observation_jitter_pixels + 1,
                    )
                )
            else:
                # OJ=0 consumes no random values and follows the original image path.
                dx = 0
                dy = 0
            shifts[f"{camera_name}_dx"] = dx
            shifts[f"{camera_name}_dy"] = dy
            images[camera_name] = _shift_rgb_image(
                obs_data[camera_name]["rgb"], dx=dx, dy=dy
            )

        self._observation_jitter_trace.append(dict(shifts))
        self._current_observation_jitter = dict(shifts)
        return images, shifts

    @torch.no_grad()
    def _encode_prompt_context(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        cached = self._prompt_context_cache.get(prompt)
        if cached is not None:
            return cached

        if self.model.text_encoder is None or self.model.tokenizer is None:
            raise RuntimeError("Prompt encoding requires a loaded text encoder and tokenizer.")

        ids, mask = self.model.tokenizer(
            prompt,
            return_mask=True,
            add_special_tokens=True,
        )
        ids = ids.to(self.text_encoder_device)
        mask = mask.to(self.text_encoder_device, dtype=torch.bool)
        context = self.model.text_encoder(ids, mask)
        seq_lens = mask.gt(0).sum(dim=1).long()
        for i, valid_len in enumerate(seq_lens):
            context[i, valid_len:] = 0

        context = context.to(device=self.device, dtype=self.model.torch_dtype)
        context_mask = torch.ones_like(mask, dtype=torch.bool, device=self.device)
        cached = (context, context_mask)
        self._prompt_context_cache[prompt] = cached
        return cached

    def _normalize_state(self, state: np.ndarray) -> torch.Tensor:
        state_meta = self.processor.shape_meta["state"]
        if len(state_meta) != 1:
            raise ValueError("Expected exactly one merged state key in shape_meta['state'].")
        state_key = state_meta[0]["key"]

        state_batch = {"state": {state_key: torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)}}
        state_batch = self.processor.action_state_transform(state_batch)
        state_batch = self.processor.normalizer.forward(state_batch)
        return state_batch["state"][state_key]

    def _denormalize_action(self, action: torch.Tensor) -> np.ndarray:
        if action.ndim == 2:
            action = action.unsqueeze(0)
        if action.ndim != 3:
            raise ValueError(f"Expected action tensor [B,T,D], got {tuple(action.shape)}")

        action_meta = self.processor.shape_meta["action"]
        if len(action_meta) != 1:
            raise ValueError("Expected exactly one merged action key in shape_meta['action'].")

        action_key = action_meta[0]["key"]
        normalizer = self.processor.normalizer.normalizers["action"][action_key]
        denorm = normalizer.backward(action.to(dtype=torch.float32, device="cpu"))
        return denorm.numpy()

    def _build_robotwin_image_tensor(self, observation: Dict[str, Any]) -> torch.Tensor:
        camera_images, _ = self._jitter_robotwin_observation(observation)
        head = _resize_rgb(camera_images["head_camera"], (320, 256))
        left = _resize_rgb(camera_images["left_camera"], (160, 128))
        right = _resize_rgb(camera_images["right_camera"], (160, 128))
        bottom = np.concatenate([left, right], axis=1)
        image = np.concatenate([head, bottom], axis=0)  # [384, 320, 3]

        image_tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(
            device=self.model.device,
            dtype=self.model.torch_dtype,
        )
        image_tensor = image_tensor * (2.0 / 255.0) - 1.0
        return image_tensor

    def _infer_action_chunk(self, observation: Dict[str, Any], instruction: str) -> np.ndarray:
        image_tensor = self._build_robotwin_image_tensor(observation)
        state_vector = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
        proprio = self._normalize_state(state_vector)

        prompt = DEFAULT_PROMPT.format(task=instruction)
        context, context_mask = self._encode_prompt_context(prompt)
        infer_kwargs = {
            "prompt": None,
            "input_image": image_tensor,
            "action_horizon": self.action_horizon,
            "proprio": proprio,
            "context": context,
            "context_mask": context_mask,
            "negative_prompt": self.negative_prompt,
            "text_cfg_scale": self.text_cfg_scale,
            "num_inference_steps": self.num_inference_steps,
            "sigma_shift": self.sigma_shift,
            "seed": self.seed,
            "rand_device": self.rand_device,
            "tiled": self.tiled,
        }
        if "num_video_frames" in inspect.signature(self.model.infer_action).parameters:
            infer_kwargs["num_video_frames"] = int(self._num_video_frames)
        infer_t0 = time.perf_counter() if self.timing_enabled else 0.0
        with torch.no_grad():
            pred = self.model.infer_action(**infer_kwargs)
        if self.timing_enabled:
            self._timing_rollout["infer_s"] += time.perf_counter() - infer_t0

        action_tensor = pred["action"]  # [T, D]
        action_chunk = self._denormalize_action(action_tensor)[0]  # [T, D]
        return action_chunk

    def _fill_action_queue(self, observation: Dict[str, Any], instruction: str) -> None:
        raw_chunk = self._infer_action_chunk(observation=observation, instruction=instruction)
        action_chunk, boundary_records = adapt_dual_arm_chunk(
            raw_chunk=raw_chunk,
            prev_action=self.last_executed_action,
            prev_prev_action=self.previous_executed_action,
            method=self.boundary_method,
            btr_net=self.btr_net,
            gate_thresh=self.btr_gate_thresh,
            gripper_safety_thresh=self.btr_gripper_safety_thresh,
            feature_space=self.btr_feature_space,
            trigger_mode=self.btr_trigger_mode,
            trigger_state=self._btr_trigger_state,
        )
        if boundary_records:
            boundary_index = self._plan_index - 1
            for record in boundary_records:
                record["plan_index"] = int(self._plan_index)
                record["boundary_index"] = int(boundary_index)
                record["method"] = self.boundary_method
                if self._current_observation_jitter is None:
                    raise RuntimeError("Missing observation-jitter record for current replan")
                record["observation_jitter_pixels"] = self.observation_jitter_pixels
                record["observation_jitter_seed"] = self._observation_jitter_seed
                record.update(self._current_observation_jitter)
            self._episode_boundary_records.extend(boundary_records)
        self._plan_index += 1
        n_exec = min(self.replan_steps, action_chunk.shape[0])
        for i in range(n_exec):
            self.pending_actions.append(np.asarray(action_chunk[i], dtype=np.float32))

    def should_request_observation(self) -> bool:
        return not self.pending_actions

    def step(self, task_env, observation: Optional[Dict[str, Any]]) -> None:
        if not self.pending_actions:
            if observation is None:
                raise ValueError(
                    "Observation is required when action queue is empty "
                    "(replan step for fastwam)."
                )
            instruction = task_env.get_instruction()
            self._fill_action_queue(observation=observation, instruction=instruction)

        if not self.pending_actions:
            logger.warning("No action generated; skip current eval step.")
            return

        action = self.pending_actions.popleft()
        sim_t0 = time.perf_counter() if self.timing_enabled else 0.0
        task_env.take_action(action, action_type="qpos")
        # This is the actual high-level qpos target sent to RoboTwin.  It is the
        # previous action for the next chunk boundary, not the unused tail of
        # the current theoretical action chunk and not a TOPP interpolation
        # sub-step internal to the simulator.
        self.previous_executed_action = (
            self.last_executed_action.copy()
            if self.last_executed_action is not None
            else None
        )
        self.last_executed_action = np.asarray(action, dtype=np.float32).copy()
        if self.timing_enabled:
            self._timing_rollout["sim_s"] += time.perf_counter() - sim_t0
        self.step_count += 1

    def reset_timing_rollout(self) -> None:
        self._timing_rollout["infer_s"] = 0.0
        self._timing_rollout["sim_s"] = 0.0

    def get_timing_rollout(self) -> Dict[str, float]:
        return {
            "infer_s": float(self._timing_rollout["infer_s"]),
            "sim_s": float(self._timing_rollout["sim_s"]),
        }

    def get_episode_boundary_records(self) -> list[dict[str, Any]]:
        return [dict(record) for record in self._episode_boundary_records]

    def get_episode_observation_jitter_metadata(self) -> dict[str, Any]:
        if self._observation_jitter_seed is None:
            raise RuntimeError("Episode observation-jitter stream was not configured")
        trace = [dict(record) for record in self._observation_jitter_trace]
        trace_json = json.dumps(
            trace,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return {
            "observation_jitter_pixels": int(self.observation_jitter_pixels),
            "observation_jitter_seed": int(self._observation_jitter_seed),
            "observation_jitter_plan_count": len(trace),
            "observation_jitter_trace_sha256": _sha256_json(trace),
            "observation_jitter_trace_json": trace_json,
        }

    def reset(self) -> None:
        self.pending_actions.clear()
        self.previous_executed_action = None
        self.last_executed_action = None
        self._episode_boundary_records.clear()
        self._btr_trigger_state = {arm: False for arm in ("left", "right")}
        self._plan_index = 0
        self._observation_jitter_seed = None
        self._observation_jitter_rng = None
        self._observation_jitter_trace.clear()
        self._current_observation_jitter = None
        self.episode_count += 1
        self.step_count = 0
        self.reset_timing_rollout()


def encode_obs(observation: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    return observation


def get_model(usr_args: Dict[str, Any]):
    sim_cfg_path = usr_args.get("sim_cfg_path")
    sim_cfg_name = usr_args.get("sim_cfg_name")
    sim_task = usr_args.get("sim_task")
    cfg = _compose_sim_cfg(
        sim_cfg_path=sim_cfg_path,
        sim_cfg_name=sim_cfg_name,
        sim_task=sim_task,
    )

    checkpoint_path = usr_args.get("ckpt_setting")
    if _is_none_like(checkpoint_path):
        raise ValueError("`ckpt_setting` is required and must be a valid checkpoint path.")

    device = str(usr_args.get("device") or cfg.EVALUATION.get("device") or "cuda")
    if device.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA is unavailable; fallback device to cpu.")
        device = "cpu"

    text_encoder_device = str(
        usr_args.get("text_encoder_device")
        or cfg.EVALUATION.get("text_encoder_device")
        or device
    )

    mixed_precision = str(usr_args.get("mixed_precision") or cfg.get("mixed_precision", "bf16"))
    model_dtype = _mixed_precision_to_model_dtype(mixed_precision)

    dataset_stats_path = _resolve_dataset_stats_path(
        dataset_stats_path=usr_args.get("dataset_stats_path"),
    )

    action_horizon = _parse_optional_int(usr_args.get("action_horizon"))
    if action_horizon is None:
        eval_horizon = _parse_optional_int(cfg.EVALUATION.get("action_horizon"))
        action_horizon = eval_horizon if eval_horizon is not None else int(cfg.data.train.num_frames) - 1
    if action_horizon <= 0:
        raise ValueError(f"`action_horizon` must be positive, got {action_horizon}")

    replan_steps = _parse_optional_int(usr_args.get("replan_steps"))
    if replan_steps is None:
        replan_steps = int(cfg.EVALUATION.get("replan_steps", 8))

    num_inference_steps = _parse_optional_int(usr_args.get("num_inference_steps"))
    if num_inference_steps is None:
        num_inference_steps = int(cfg.EVALUATION.get("num_inference_steps", cfg.eval_num_inference_steps))

    sigma_shift = _parse_optional_float(usr_args.get("sigma_shift"))
    if sigma_shift is None:
        sigma_shift = _parse_optional_float(cfg.EVALUATION.get("sigma_shift"))

    seed = _parse_optional_int(usr_args.get("seed"))
    text_cfg_scale = float(usr_args.get("text_cfg_scale", cfg.EVALUATION.get("text_cfg_scale", 1.0)))
    negative_prompt = str(usr_args.get("negative_prompt", cfg.EVALUATION.get("negative_prompt", "")))
    rand_device = str(usr_args.get("rand_device", cfg.EVALUATION.get("rand_device", "cpu")))
    tiled = _parse_bool(usr_args.get("tiled", cfg.EVALUATION.get("tiled", False)))
    timing_enabled = _parse_bool(
        usr_args.get("timing_enabled", cfg.EVALUATION.get("timing_enabled", False))
    )

    boundary_method = str(
        usr_args.get("boundary_method")
        or cfg.EVALUATION.get("boundary_method")
        or "none"
    ).strip().lower()
    btr_checkpoint_value = usr_args.get("btr_checkpoint_path")
    if _is_none_like(btr_checkpoint_value):
        btr_checkpoint_path = None
    else:
        btr_checkpoint_path = Path(str(btr_checkpoint_value)).expanduser().resolve()
    btr_gate_thresh = float(
        usr_args.get("btr_gate_thresh", cfg.EVALUATION.get("btr_gate_thresh", 0.33))
    )
    btr_gripper_safety_thresh = float(
        usr_args.get(
            "btr_gripper_safety_thresh",
            cfg.EVALUATION.get("btr_gripper_safety_thresh", 0.3),
        )
    )
    btr_feature_space = str(
        usr_args.get(
            "btr_feature_space",
            cfg.EVALUATION.get("btr_feature_space", "robotwin_joint"),
        )
    )
    btr_trigger_mode = str(
        usr_args.get(
            "btr_trigger_mode",
            cfg.EVALUATION.get("btr_trigger_mode", BTR_LEVEL_TRIGGER_MODE),
        )
    )
    observation_jitter_pixels = int(
        usr_args.get(
            "observation_jitter_pixels",
            cfg.EVALUATION.get("observation_jitter_pixels", 0),
        )
    )
    left_arm_dim = int(usr_args.get("left_arm_dim", 6))
    right_arm_dim = int(usr_args.get("right_arm_dim", 6))

    policy = WorldActionRobotWinPolicy(
        model_cfg=cfg.model,
        processor_cfg=cfg.data.train.processor,
        checkpoint_path=str(checkpoint_path),
        dataset_stats_path=dataset_stats_path,
        device=device,
        text_encoder_device=text_encoder_device,
        model_dtype=model_dtype,
        action_horizon=action_horizon,
        replan_steps=replan_steps,
        num_inference_steps=num_inference_steps,
        sigma_shift=sigma_shift,
        seed=seed,
        text_cfg_scale=text_cfg_scale,
        negative_prompt=negative_prompt,
        rand_device=rand_device,
        tiled=tiled,
        timing_enabled=timing_enabled,
        num_video_frames=(int(cfg.data.train.num_frames) - 1) // int(cfg.data.train.action_video_freq_ratio) + 1,
        boundary_method=boundary_method,
        btr_checkpoint_path=btr_checkpoint_path,
        btr_gate_thresh=btr_gate_thresh,
        btr_gripper_safety_thresh=btr_gripper_safety_thresh,
        btr_feature_space=btr_feature_space,
        btr_trigger_mode=btr_trigger_mode,
        observation_jitter_pixels=observation_jitter_pixels,
        left_arm_dim=left_arm_dim,
        right_arm_dim=right_arm_dim,
    )
    return policy


def eval(TASK_ENV, model, observation: Optional[Dict[str, Any]]):
    obs = encode_obs(observation)
    model.step(TASK_ENV, obs)


def reset_model(model):
    model.reset()
