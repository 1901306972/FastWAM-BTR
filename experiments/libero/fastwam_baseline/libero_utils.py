"""Utils for evaluating policies in LIBERO simulation environments."""

import math
import operator
import pathlib
import time
from typing import Any

import imageio
from PIL import Image, ImageDraw
import numpy as np
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv, SubprocVectorEnv
from fastwam.utils.video_io import save_mp4

DATE = time.strftime("%Y_%m_%d")
DATE_TIME = time.strftime("%Y_%m_%d-%H_%M_%S")
LIBERO_ENV_RESOLUTION = 256  # resolution used to render training data


_FASTWAM_OFFSCREEN_SAMPLES_ATTR = "_fastwam_offscreen_samples"


def _load_mujoco_module():
    """Import MuJoCo only after the caller has selected its GL backend."""

    try:
        import mujoco
    except Exception as exc:  # pragma: no cover - depends on runtime installation
        raise RuntimeError(
            "MuJoCo is required to configure the offscreen renderer."
        ) from exc
    return mujoco


def _require_offscreen_render_context(env: Any) -> tuple[Any, Any]:
    sim = getattr(env, "sim", None)
    if sim is None:
        raise RuntimeError(
            "LIBERO environment has no direct sim object; cannot bind its "
            "offscreen renderer context."
        )
    context = getattr(sim, "_render_context_offscreen", None)
    if context is None:
        raise RuntimeError(
            "LIBERO simulator has no initialized offscreen render context. "
            "Call env.reset() before configuring renderer samples."
        )
    if getattr(context, "gl_ctx", None) is None:
        raise RuntimeError("Offscreen renderer context has no GL context.")
    if getattr(context, "con", None) is None:
        raise RuntimeError("Offscreen renderer context has no MuJoCo MjrContext.")
    return sim, context


def _context_offscreen_samples(context: Any) -> int:
    value = getattr(context.con, "offSamples", None)
    if value is None:
        raise RuntimeError(
            "MuJoCo MjrContext does not expose the actual offscreen sample count."
        )
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError(
            f"Invalid MuJoCo MjrContext.offSamples value: {value!r}."
        ) from exc


def _model_offscreen_samples(sim: Any) -> int:
    try:
        value = sim.model.vis.quality.offsamples
    except AttributeError as exc:
        raise RuntimeError(
            "MuJoCo model does not expose vis.quality.offsamples."
        ) from exc
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError(
            f"Invalid MuJoCo model vis.quality.offsamples value: {value!r}."
        ) from exc


def activate_offscreen_render_context(env: Any) -> int:
    """Make ``env``'s offscreen GL context current and bind its framebuffer.

    Robosuite's ``MjSim.render`` assumes that its context is already current.
    That assumption is unsafe when multiple paired environments coexist in one
    process.  Call this immediately before every operation that can render.

    Returns:
        The actual ``MjrContext.offSamples`` value after activation.
    """

    sim, context = _require_offscreen_render_context(env)
    try:
        context.gl_ctx.make_current()
    except Exception as exc:
        raise RuntimeError("Failed to activate the offscreen GL context.") from exc

    actual_samples = _context_offscreen_samples(context)
    expected_samples = getattr(
        context, _FASTWAM_OFFSCREEN_SAMPLES_ATTR, None
    )
    if expected_samples is not None:
        expected_samples = int(expected_samples)
        model_samples = _model_offscreen_samples(sim)
        if model_samples != expected_samples:
            raise RuntimeError(
                "Offscreen renderer model sample count changed after configuration: "
                f"expected={expected_samples}, actual={model_samples}."
            )
        if actual_samples != expected_samples:
            raise RuntimeError(
                "Offscreen MjrContext sample count changed after configuration: "
                f"expected={expected_samples}, actual={actual_samples}."
            )

    mujoco = _load_mujoco_module()
    try:
        mujoco.mjr_setBuffer(
            mujoco.mjtFramebuffer.mjFB_OFFSCREEN,
            context.con,
        )
    except Exception as exc:
        raise RuntimeError(
            "Failed to bind the MuJoCo offscreen framebuffer."
        ) from exc
    return actual_samples


def configure_offscreen_renderer_samples(env: Any, samples: int) -> dict[str, int]:
    """Rebuild ``env``'s MjrContext with an exact offscreen MSAA count.

    MuJoCo reads ``model.vis.quality.offsamples`` only while constructing an
    ``MjrContext``.  Updating the model field alone therefore does not alter an
    already-created LIBERO renderer.  This function changes the model setting,
    constructs a fresh context on the environment's active GL context, and
    verifies the driver-reported ``offSamples`` value.  Any unsupported,
    clamped, or later-mutated value fails closed.

    This is deliberately not called by :func:`get_libero_env`; experiments
    must opt into a renderer protocol explicitly after ``env.reset()``.
    """

    if isinstance(samples, (bool, np.bool_)):
        raise TypeError("offscreen renderer samples must be an integer, not bool")
    try:
        requested_samples = operator.index(samples)
    except TypeError as exc:
        raise TypeError("offscreen renderer samples must be an integer") from exc
    if requested_samples < 0:
        raise ValueError("offscreen renderer samples must be non-negative")

    sim, context = _require_offscreen_render_context(env)
    try:
        raw_model = sim.model._model
    except AttributeError as exc:
        raise RuntimeError(
            "LIBERO simulator model has no underlying MuJoCo model."
        ) from exc

    old_con = context.con
    old_model_samples = _model_offscreen_samples(sim)
    mujoco = _load_mujoco_module()
    new_con = None

    try:
        context.gl_ctx.make_current()
        sim.model.vis.quality.offsamples = requested_samples
        configured_model_samples = _model_offscreen_samples(sim)
        if configured_model_samples != requested_samples:
            raise RuntimeError(
                "MuJoCo rejected the requested model offscreen sample count: "
                f"requested={requested_samples}, actual={configured_model_samples}."
            )

        new_con = mujoco.MjrContext(
            raw_model,
            mujoco.mjtFontScale.mjFONTSCALE_150,
        )
        mujoco.mjr_setBuffer(
            mujoco.mjtFramebuffer.mjFB_OFFSCREEN,
            new_con,
        )
        actual_samples = int(new_con.offSamples)
        if actual_samples != requested_samples:
            raise RuntimeError(
                "MuJoCo did not create the requested offscreen sample count: "
                f"requested={requested_samples}, actual={actual_samples}."
            )
    except Exception as exc:
        sim.model.vis.quality.offsamples = old_model_samples
        if new_con is not None:
            try:
                new_con.free()
            except Exception:
                pass
        try:
            context.gl_ctx.make_current()
            mujoco.mjr_setBuffer(
                mujoco.mjtFramebuffer.mjFB_OFFSCREEN,
                old_con,
            )
        except Exception:
            pass
        if isinstance(exc, RuntimeError):
            raise
        raise RuntimeError(
            "Failed to rebuild the MuJoCo offscreen render context."
        ) from exc

    context.con = new_con
    setattr(
        context,
        _FASTWAM_OFFSCREEN_SAMPLES_ATTR,
        requested_samples,
    )
    try:
        old_con.free()
    except Exception as exc:
        raise RuntimeError(
            "Configured the new renderer but failed to release the old MjrContext."
        ) from exc

    actual_samples = activate_offscreen_render_context(env)
    if actual_samples != requested_samples:  # defensive: activation also checks
        raise RuntimeError(
            "Offscreen renderer verification changed after context activation: "
            f"requested={requested_samples}, actual={actual_samples}."
        )
    return {
        "requested": int(requested_samples),
        "actual": int(actual_samples),
    }


def get_libero_env(task, resolution, seed, env_num=1):
    """Initializes and returns the LIBERO environment, along with the task description."""
    task_description = task.language
    task_bddl_file = (
        pathlib.Path(get_libero_path("bddl_files"))
        / task.problem_folder
        / task.bddl_file
    )
    env_args = {
        "bddl_file_name": task_bddl_file,
        "camera_heights": resolution,
        "camera_widths": resolution,
    }
    if env_num > 1:
        env = SubprocVectorEnv([lambda: OffScreenRenderEnv(**env_args) for _ in range(env_num)])
    else:
        env = OffScreenRenderEnv(**env_args)
    env.seed(
        seed
    )  # IMPORTANT: seed seems to affect object positions even when using fixed initial state
    return env, task_description

def get_libero_dummy_action():
    """Get dummy/no-op action, used to roll out the simulation while the robot does nothing."""
    return [0, 0, 0, 0, 0, 0, -1]

def get_libero_image(obs):
    """Extracts image from observations and preprocesses it."""
    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    # IMPORTANT: rotate 180 degrees to match train preprocessing
    
    # [yc] wrist image
    wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    # IMPORTANT: rotate 180 degrees to match train preprocessing
    
    return {
        "image": img,
        "wrist_image": wrist_img
    }

def save_rollout_video(rollout_dir, rollout_images, idx, success, task_description, log_file=None, fps=24):
    """Saves an MP4 replay of an episode."""
    processed_task_description = task_description.lower().replace(" ", "_").replace("\n", "_").replace(".", "_")[:50]
    mp4_path = f"{rollout_dir}/{DATE_TIME}--episode={idx}--success={success}--task={processed_task_description}.mp4"
    video_writer = imageio.get_writer(mp4_path, fps=fps)
    for img in rollout_images:
        if isinstance(img, dict):
            image = []
            for key, value in img.items():
                value_array = np.array(value) if isinstance(value, Image.Image) else value.copy()
                pil_img = Image.fromarray(value_array)
                draw = ImageDraw.Draw(pil_img)
                draw.text((10, 10), f"{key}", fill=(255, 255, 255))
                image.append(np.array(pil_img))
            frame = np.concatenate(image, axis=1)
        elif isinstance(img, Image.Image):
            frame = np.array(img.convert("RGB"))
        else:
            frame = np.array(img)
        video_writer.append_data(frame)
    video_writer.close()
    print(f"Saved rollout MP4 at path {mp4_path}")
    if log_file is not None:
        log_file.write(f"Saved rollout MP4 at path {mp4_path}\n")
    return mp4_path


def save_prediction_video(
    rollout_dir,
    gt_frames,
    pred_frames,
    idx,
    replan_idx,
    success,
    task_description,
    log_file=None,
    fps=8,
):
    """Saves an MP4 comparison of ground-truth and predicted future frames for one replanning clip."""
    num_frames = min(len(gt_frames), len(pred_frames))
    if num_frames <= 0:
        raise ValueError("Cannot save prediction video with empty GT/pred frame lists.")

    stitched_frames = []
    for gt_frame, pred_frame in zip(gt_frames[:num_frames], pred_frames[:num_frames]):
        if isinstance(gt_frame, dict):
            gt_images = []
            for value in gt_frame.values():
                value_array = np.array(value) if isinstance(value, Image.Image) else value.copy()
                gt_images.append(value_array)
            gt_image = np.concatenate(gt_images, axis=1)
        elif isinstance(gt_frame, Image.Image):
            gt_image = np.array(gt_frame.convert("RGB"))
        else:
            gt_image = np.array(gt_frame)

        if isinstance(pred_frame, Image.Image):
            pred_image = np.array(pred_frame.convert("RGB"))
        else:
            pred_image = np.array(pred_frame)

        target_h, target_w = pred_image.shape[:2]
        if gt_image.shape[:2] != (target_h, target_w):
            gt_image = np.array(
                Image.fromarray(gt_image).resize((target_w, target_h), resample=Image.BILINEAR)
            )

        gt_pil = Image.fromarray(gt_image)
        ImageDraw.Draw(gt_pil).text((10, 10), "gt", fill=(255, 255, 255))
        pred_pil = Image.fromarray(pred_image)
        ImageDraw.Draw(pred_pil).text((10, 10), "pred", fill=(255, 255, 255))
        stitched_frames.append(
            Image.fromarray(np.concatenate([np.array(pred_pil), np.array(gt_pil)], axis=0))
        )

    processed_task_description = task_description.lower().replace(" ", "_").replace("\n", "_").replace(".", "_")[:50]
    try:
        replan_tag = f"{int(replan_idx):04d}"
    except (TypeError, ValueError):
        replan_tag = str(replan_idx)
    mp4_path = (
        f"{rollout_dir}/{DATE_TIME}--episode={idx}--success={success}"
        f"--task={processed_task_description}--replan={replan_tag}--gt-pred.mp4"
    )
    save_mp4(stitched_frames, mp4_path, fps=fps)
    print(f"Saved predicted future comparison MP4 at path {mp4_path}")
    if log_file is not None:
        log_file.write(f"Saved predicted future comparison MP4 at path {mp4_path}\n")
    return mp4_path

def binarize_gripper_open(open_val: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(open_val, dtype=np.float32).reshape(-1)
    v = float(arr[0])
    bin_val = (v > 0.5)
    return np.asarray(bin_val, dtype=np.float32)


def quat2axisangle(quat):
    """
    Copied from robosuite: https://github.com/ARISE-Initiative/robosuite/blob/eafb81f54ffc104f905ee48a16bb15f059176ad3/robosuite/utils/transform_utils.py#L490C1-L512C55

    Converts quaternion to axis-angle format.
    Returns a unit vector direction scaled by its angle in radians.

    Args:
        quat (np.array): (x,y,z,w) vec4 float angles

    Returns:
        np.array: (ax,ay,az) axis-angle exponential coordinates
    """
    # clip quaternion
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den

def invert_gripper_action(action):
    """
    Flips the sign of the gripper action (last dimension of action vector).
    This is necessary for some environments where -1 = open, +1 = close, since
    the RLDS dataloader aligns gripper actions such that 0 = close, 1 = open.
    """
    action[..., -1] = action[..., -1] * -1.0
    return action
