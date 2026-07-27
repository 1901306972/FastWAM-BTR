"""RoboTwin adapter for the LIBERO-trained 7-D BTR network.

RoboTwin emits 14-D absolute dual-arm qpos targets.  The historical adapter
split those targets into two 7-D vectors and computed BTR features directly in
joint space.  ``aloha_tcp_libero`` instead converts each arm's consecutive
qpos targets into LIBERO-like TCP delta actions before triage:

    [delta_position / 0.05, relative_axis_angle / 0.5, binary gripper (+1/-1)]

The converted actions are feature inputs only.  When BTR triggers, the
original qpos target chunk is repaired with the unchanged blend-5 soft-gating
operator, and both RoboTwin gripper dimensions remain bitwise unchanged.
"""

from __future__ import annotations

import hashlib
import math
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch

from fastwam.btr_net import BTR_FEATURE_NAMES, BTRNet, boundary_features_np, naive_blend

ROBOTWIN_ACTION_DIM = 14
ROBOTWIN_ARM_DIM = 7
ROBOTWIN_ARM_SLICES = (
    ("left", slice(0, 7), 6),
    ("right", slice(7, 14), 13),
)
ROBOTWIN_GRIPPER_INDICES = (6, 13)

ROBOTWIN_JOINT_FEATURE_SPACE = "robotwin_joint"
ALOHA_TCP_LIBERO_FEATURE_SPACE = "aloha_tcp_libero"
ROBOTWIN_FEATURE_SPACES = (
    ROBOTWIN_JOINT_FEATURE_SPACE,
    ALOHA_TCP_LIBERO_FEATURE_SPACE,
)
BTR_LEVEL_TRIGGER_MODE = "level"
BTR_RISING_EDGE_TRIGGER_MODE = "rising_edge"
BTR_TRIGGER_MODES = (
    BTR_LEVEL_TRIGGER_MODE,
    BTR_RISING_EDGE_TRIGGER_MODE,
)

LIBERO_POSITION_SCALE_METERS = 0.05
LIBERO_ROTATION_SCALE_RADIANS = 0.5
ROBOTWIN_GRIPPER_OPEN_THRESHOLD = 0.5
ALOHA_TCP_OFFSET_METERS = 0.12
ALOHA_ROOT_POSITION = np.array([0.0, -0.65, 0.0], dtype=np.float64)
ALOHA_ROOT_YAW_RADIANS = math.pi / 2.0
ALOHA_URDF_PATH = (
    Path(__file__).resolve().parents[3]
    / "third_party"
    / "RoboTwin"
    / "assets"
    / "embodiments"
    / "aloha-agilex"
    / "urdf"
    / "arx5_description_isaac.urdf"
)


def array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(value))
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("utf-8"))
    digest.update(str(tuple(array.shape)).encode("utf-8"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _validate_chunk(
    raw_chunk: np.ndarray,
    prev_action: np.ndarray | None,
    prev_prev_action: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    raw = np.asarray(raw_chunk, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != ROBOTWIN_ACTION_DIM:
        raise ValueError(
            f"RoboTwin raw chunk must have shape [T,{ROBOTWIN_ACTION_DIM}], got {raw.shape}"
        )
    if raw.shape[0] < 1:
        raise ValueError("RoboTwin raw chunk must contain at least one action")

    def optional_action(value: np.ndarray | None, label: str) -> np.ndarray | None:
        if value is None:
            return None
        action = np.asarray(value, dtype=np.float32)
        if action.shape != (ROBOTWIN_ACTION_DIM,):
            raise ValueError(
                f"RoboTwin {label} action must have shape "
                f"[{ROBOTWIN_ACTION_DIM}], got {action.shape}"
            )
        return action

    prev = optional_action(prev_action, "previous")
    prev_prev = optional_action(prev_prev_action, "second-previous")
    if prev is None and prev_prev is not None:
        raise ValueError("Second-previous action was supplied without a previous action")
    return raw, prev, prev_prev


def _rotation_about_axis(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    if norm <= 0.0:
        raise ValueError("URDF revolute joint has a zero axis")
    x, y, z = axis / norm
    c = math.cos(float(angle))
    s = math.sin(float(angle))
    one_minus_c = 1.0 - c
    return np.array(
        [
            [c + x * x * one_minus_c, x * y * one_minus_c - z * s, x * z * one_minus_c + y * s],
            [y * x * one_minus_c + z * s, c + y * y * one_minus_c, y * z * one_minus_c - x * s],
            [z * x * one_minus_c - y * s, z * y * one_minus_c + x * s, c + z * z * one_minus_c],
        ],
        dtype=np.float64,
    )


def _rpy_matrix(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = (float(value) for value in rpy)
    return (
        _rotation_about_axis(np.array([0.0, 0.0, 1.0]), yaw)
        @ _rotation_about_axis(np.array([0.0, 1.0, 0.0]), pitch)
        @ _rotation_about_axis(np.array([1.0, 0.0, 0.0]), roll)
    )


def _transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = np.asarray(rotation, dtype=np.float64)
    result[:3, 3] = np.asarray(translation, dtype=np.float64)
    return result


@lru_cache(maxsize=4)
def _aloha_urdf_chain(
    arm: str,
    urdf_path: str,
) -> tuple[tuple[str, str, np.ndarray, np.ndarray, np.ndarray], ...]:
    if arm not in {"left", "right"}:
        raise ValueError(f"Unsupported ALOHA arm: {arm!r}")
    path = Path(urdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"ALOHA URDF not found: {path}")

    root = ET.parse(path).getroot()
    joints_by_child: dict[str, ET.Element] = {}
    for joint in root.findall("joint"):
        child = joint.find("child")
        if child is not None:
            joints_by_child[str(child.attrib["link"])] = joint

    prefix = "fl" if arm == "left" else "fr"
    link = f"{prefix}_link6"
    reversed_chain: list[ET.Element] = []
    while link in joints_by_child:
        joint = joints_by_child[link]
        reversed_chain.append(joint)
        parent = joint.find("parent")
        if parent is None:
            raise ValueError(f"URDF joint {joint.attrib.get('name')} has no parent")
        link = str(parent.attrib["link"])

    expected_revolute = tuple(f"{prefix}_joint{index}" for index in range(1, 7))
    parsed: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray]] = []
    parsed_revolute: list[str] = []
    for joint in reversed(reversed_chain):
        name = str(joint.attrib["name"])
        joint_type = str(joint.attrib["type"])
        origin = joint.find("origin")
        xyz = np.fromstring(
            origin.attrib.get("xyz", "0 0 0") if origin is not None else "0 0 0",
            sep=" ",
            dtype=np.float64,
        )
        rpy = np.fromstring(
            origin.attrib.get("rpy", "0 0 0") if origin is not None else "0 0 0",
            sep=" ",
            dtype=np.float64,
        )
        axis_node = joint.find("axis")
        axis = np.fromstring(
            axis_node.attrib.get("xyz", "1 0 0") if axis_node is not None else "1 0 0",
            sep=" ",
            dtype=np.float64,
        )
        if xyz.shape != (3,) or rpy.shape != (3,) or axis.shape != (3,):
            raise ValueError(f"Malformed transform in ALOHA URDF joint {name}")
        if joint_type in {"revolute", "continuous"}:
            parsed_revolute.append(name)
        parsed.append((name, joint_type, xyz, rpy, axis))

    if tuple(parsed_revolute) != expected_revolute:
        raise ValueError(
            f"Unexpected {arm} ALOHA chain: {tuple(parsed_revolute)} != {expected_revolute}"
        )
    return tuple(parsed)


def aloha_tcp_pose(
    arm_joint_positions: np.ndarray,
    *,
    arm: str,
    urdf_path: str | Path = ALOHA_URDF_PATH,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the ALOHA TCP world position and rotation for six arm joints."""

    qpos = np.asarray(arm_joint_positions, dtype=np.float64)
    if qpos.shape != (6,):
        raise ValueError(f"ALOHA arm qpos must have shape [6], got {qpos.shape}")
    prefix = "fl" if arm == "left" else "fr"
    qpos_by_joint = {
        f"{prefix}_joint{index}": float(qpos[index - 1]) for index in range(1, 7)
    }

    pose = np.eye(4, dtype=np.float64)
    for name, joint_type, xyz, rpy, axis in _aloha_urdf_chain(arm, str(urdf_path)):
        pose = pose @ _transform(_rpy_matrix(rpy), xyz)
        if joint_type in {"revolute", "continuous"}:
            pose = pose @ _transform(
                _rotation_about_axis(axis, qpos_by_joint[name]),
                np.zeros(3, dtype=np.float64),
            )

    root_rotation = _rotation_about_axis(
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
        ALOHA_ROOT_YAW_RADIANS,
    )
    pose = _transform(root_rotation, ALOHA_ROOT_POSITION) @ pose
    rotation = pose[:3, :3]
    position = pose[:3, 3] + rotation @ np.array(
        [ALOHA_TCP_OFFSET_METERS, 0.0, 0.0], dtype=np.float64
    )
    return position, rotation


def _rotation_vector(rotation: np.ndarray) -> np.ndarray:
    matrix = np.asarray(rotation, dtype=np.float64)
    cosine = float(np.clip((np.trace(matrix) - 1.0) / 2.0, -1.0, 1.0))
    angle = math.acos(cosine)
    skew = np.array(
        [
            matrix[2, 1] - matrix[1, 2],
            matrix[0, 2] - matrix[2, 0],
            matrix[1, 0] - matrix[0, 1],
        ],
        dtype=np.float64,
    )
    if angle < 1e-7:
        return 0.5 * skew
    sine = math.sin(angle)
    if abs(sine) < 1e-7:
        # Consecutive Fast-WAM qpos targets are never near pi in the evaluated
        # cohort, but keep a deterministic fallback for malformed inputs.
        eigenvalues, eigenvectors = np.linalg.eig(matrix)
        index = int(np.argmin(np.abs(eigenvalues - 1.0)))
        axis = np.real(eigenvectors[:, index])
        axis /= max(float(np.linalg.norm(axis)), 1e-12)
        return axis * angle
    return skew * (angle / (2.0 * sine))


def _aloha_transition_to_libero_action(
    previous: np.ndarray,
    current: np.ndarray,
    *,
    arm: str,
) -> np.ndarray:
    previous = np.asarray(previous, dtype=np.float64)
    current = np.asarray(current, dtype=np.float64)
    if previous.shape != (ROBOTWIN_ARM_DIM,) or current.shape != (ROBOTWIN_ARM_DIM,):
        raise ValueError("ALOHA transition inputs must each have shape [7]")
    previous_position, previous_rotation = aloha_tcp_pose(previous[:6], arm=arm)
    current_position, current_rotation = aloha_tcp_pose(current[:6], arm=arm)
    relative_rotation = previous_rotation.T @ current_rotation
    return np.concatenate(
        (
            (current_position - previous_position) / LIBERO_POSITION_SCALE_METERS,
            _rotation_vector(relative_rotation) / LIBERO_ROTATION_SCALE_RADIANS,
            np.array(
                [
                    -1.0
                    if float(current[6]) > ROBOTWIN_GRIPPER_OPEN_THRESHOLD
                    else 1.0
                ],
                dtype=np.float64,
            ),
        )
    ).astype(np.float32)


def align_aloha_arm_chunk_to_libero(
    raw_arm_chunk: np.ndarray,
    prev_arm_action: np.ndarray,
    prev_prev_arm_action: np.ndarray,
    *,
    arm: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert an absolute ALOHA qpos boundary to LIBERO-like delta actions."""

    raw = np.asarray(raw_arm_chunk, dtype=np.float32)
    prev = np.asarray(prev_arm_action, dtype=np.float32)
    prev_prev = np.asarray(prev_prev_arm_action, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != ROBOTWIN_ARM_DIM:
        raise ValueError(f"ALOHA arm chunk must have shape [T,7], got {raw.shape}")
    aligned_prev = _aloha_transition_to_libero_action(prev_prev, prev, arm=arm)
    aligned_raw = np.empty_like(raw)
    previous = prev
    for index, current in enumerate(raw):
        aligned_raw[index] = _aloha_transition_to_libero_action(previous, current, arm=arm)
        previous = current
    return aligned_raw, aligned_prev


def _infer_gate_from_features(
    btr_net: BTRNet,
    features: dict[str, float],
) -> tuple[float, float, float]:
    feature_tensor = torch.tensor(
        [features[name] for name in BTR_FEATURE_NAMES], dtype=torch.float32
    )
    with torch.no_grad():
        logits = btr_net.logits_from_features(feature_tensor)
        probabilities = torch.sigmoid(logits)[0]
    p_harmful = float(probabilities[0].cpu())
    p_intentional = float(probabilities[1].cpu())
    return p_harmful, p_intentional, p_harmful * (1.0 - p_intentional)


def adapt_dual_arm_chunk(
    raw_chunk: np.ndarray,
    prev_action: np.ndarray | None,
    prev_prev_action: np.ndarray | None = None,
    *,
    method: str,
    btr_net: BTRNet | None,
    gate_thresh: float,
    gripper_safety_thresh: float,
    feature_space: str = ROBOTWIN_JOINT_FEATURE_SPACE,
    trigger_mode: str = BTR_LEVEL_TRIGGER_MODE,
    trigger_state: dict[str, bool] | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Adapt a 14-D RoboTwin chunk and return one audit record per arm."""

    raw, prev, prev_prev = _validate_chunk(raw_chunk, prev_action, prev_prev_action)
    normalized_method = str(method).strip().lower()
    normalized_feature_space = str(feature_space).strip().lower()
    normalized_trigger_mode = str(trigger_mode).strip().lower()
    if normalized_method not in {"none", "btr"}:
        raise ValueError(f"Unsupported RoboTwin boundary method: {method!r}")
    if normalized_feature_space not in ROBOTWIN_FEATURE_SPACES:
        raise ValueError(f"Unsupported RoboTwin BTR feature space: {feature_space!r}")
    if normalized_trigger_mode not in BTR_TRIGGER_MODES:
        raise ValueError(f"Unsupported RoboTwin BTR trigger mode: {trigger_mode!r}")
    if normalized_trigger_mode == BTR_RISING_EDGE_TRIGGER_MODE and trigger_state is None:
        raise ValueError("rising_edge trigger mode requires episode-local trigger_state")
    if normalized_method == "btr" and btr_net is None:
        raise ValueError("method='btr' requires a loaded BTR network")
    if normalized_method == "none" and btr_net is not None:
        raise ValueError("method='none' must not receive a BTR network")
    if btr_net is not None and btr_net.gripper_index != ROBOTWIN_ARM_DIM - 1:
        raise ValueError(
            "RoboTwin adapter requires the frozen BTR gripper index to be 6, "
            f"got {btr_net.gripper_index}"
        )

    adapted = raw.copy()
    if prev is None:
        return adapted, []
    if normalized_feature_space == ALOHA_TCP_LIBERO_FEATURE_SPACE and prev_prev is None:
        # A LIBERO-like previous delta action needs two actually executed qpos
        # targets.  Do not fabricate a zero previous action at episode start.
        return adapted, []

    records: list[dict[str, Any]] = []
    for arm_name, arm_slice, full_gripper_index in ROBOTWIN_ARM_SLICES:
        raw_arm = raw[:, arm_slice]
        prev_arm = prev[arm_slice]
        aligned_raw: np.ndarray | None = None
        aligned_prev: np.ndarray | None = None
        if normalized_feature_space == ALOHA_TCP_LIBERO_FEATURE_SPACE:
            assert prev_prev is not None
            aligned_raw, aligned_prev = align_aloha_arm_chunk_to_libero(
                raw_arm,
                prev_arm,
                prev_prev[arm_slice],
                arm=arm_name,
            )
            features = boundary_features_np(
                aligned_raw,
                aligned_prev,
                gripper_index=ROBOTWIN_ARM_DIM - 1,
            )
        else:
            features = boundary_features_np(
                raw_arm,
                prev_arm,
                gripper_index=ROBOTWIN_ARM_DIM - 1,
            )

        p_harmful: float | None = None
        p_intentional: float | None = None
        gate: float | None = None
        repaired = False
        preserved_by_gripper_safety: bool | None = None
        gate_above_threshold: bool | None = None
        gate_was_above_threshold: bool | None = None
        preserved_by_trigger_mode: bool | None = None
        repair_strength = 0.0

        if normalized_method == "btr":
            assert btr_net is not None
            p_harmful, p_intentional, gate = _infer_gate_from_features(btr_net, features)
            preserved_by_gripper_safety = (
                float(features["gtrans"]) > float(gripper_safety_thresh)
            )
            gate_above_threshold = gate > float(gate_thresh)
            gate_was_above_threshold = (
                bool(trigger_state.get(arm_name, False))
                if trigger_state is not None
                else False
            )
            trigger_allowed = gate_above_threshold and (
                normalized_trigger_mode == BTR_LEVEL_TRIGGER_MODE
                or not gate_was_above_threshold
            )
            preserved_by_trigger_mode = gate_above_threshold and not trigger_allowed
            if trigger_state is not None:
                trigger_state[arm_name] = gate_above_threshold
            if not preserved_by_gripper_safety and trigger_allowed:
                blended_arm = naive_blend(
                    raw_arm,
                    prev_arm,
                    blend_steps=btr_net.blend_steps,
                    gripper_index=ROBOTWIN_ARM_DIM - 1,
                )
                adapted[:, arm_slice] = raw_arm + gate * (blended_arm - raw_arm)
                repaired = True
                repair_strength = gate

        if not np.array_equal(adapted[:, full_gripper_index], raw[:, full_gripper_index]):
            raise AssertionError(f"BTR changed protected RoboTwin {arm_name} gripper")

        qpos_raw_jump = float(np.linalg.norm(raw_arm[0] - prev_arm))
        qpos_adapted_jump = float(np.linalg.norm(adapted[0, arm_slice] - prev_arm))
        records.append(
            {
                "arm": arm_name,
                "feature_space": normalized_feature_space,
                "feature_position_scale_m": (
                    LIBERO_POSITION_SCALE_METERS
                    if normalized_feature_space == ALOHA_TCP_LIBERO_FEATURE_SPACE
                    else None
                ),
                "feature_rotation_scale_rad": (
                    LIBERO_ROTATION_SCALE_RADIANS
                    if normalized_feature_space == ALOHA_TCP_LIBERO_FEATURE_SPACE
                    else None
                ),
                "feature_gripper_mapping": (
                    "robotwin_gripper>0.5?open=-1:closed=+1"
                    if normalized_feature_space == ALOHA_TCP_LIBERO_FEATURE_SPACE
                    else "identity"
                ),
                **features,
                "p_harmful": p_harmful,
                "p_intentional": p_intentional,
                "gate": gate,
                "gate_threshold": (
                    float(gate_thresh) if normalized_method == "btr" else None
                ),
                "trigger_mode": (
                    normalized_trigger_mode if normalized_method == "btr" else None
                ),
                "gate_above_threshold": (
                    int(gate_above_threshold)
                    if gate_above_threshold is not None
                    else None
                ),
                "gate_was_above_threshold": (
                    int(gate_was_above_threshold)
                    if gate_was_above_threshold is not None
                    else None
                ),
                "preserved_by_trigger_mode": (
                    int(preserved_by_trigger_mode)
                    if preserved_by_trigger_mode is not None
                    else None
                ),
                "gripper_safety_threshold": (
                    float(gripper_safety_thresh) if normalized_method == "btr" else None
                ),
                "repair_strength": float(repair_strength),
                "repaired": int(repaired),
                "preserved_by_gripper_safety": (
                    int(preserved_by_gripper_safety)
                    if preserved_by_gripper_safety is not None
                    else None
                ),
                "raw_jump": float(features["jump"]),
                "adapted_jump": qpos_adapted_jump,
                "qpos_raw_jump": qpos_raw_jump,
                "qpos_adapted_jump": qpos_adapted_jump,
                "prev_arm_action_hash": array_sha256(prev_arm),
                "prev_prev_arm_action_hash": (
                    array_sha256(prev_prev[arm_slice]) if prev_prev is not None else None
                ),
                "raw_arm_chunk_hash": array_sha256(raw_arm),
                "adapted_arm_chunk_hash": array_sha256(adapted[:, arm_slice]),
                "aligned_prev_arm_action_hash": (
                    array_sha256(aligned_prev) if aligned_prev is not None else None
                ),
                "aligned_raw_arm_chunk_hash": (
                    array_sha256(aligned_raw) if aligned_raw is not None else None
                ),
                "gripper_unchanged": 1,
            }
        )

    raw_hash = array_sha256(raw)
    adapted_hash = array_sha256(adapted)
    prev_hash = array_sha256(prev)
    prev_prev_hash = array_sha256(prev_prev) if prev_prev is not None else None
    for record in records:
        record["prev_action_hash"] = prev_hash
        record["prev_prev_action_hash"] = prev_prev_hash
        record["raw_chunk_hash"] = raw_hash
        record["adapted_chunk_hash"] = adapted_hash

    return adapted, records
