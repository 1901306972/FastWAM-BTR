from collections import deque

import numpy as np
import pytest
import torch

from experiments.robotwin.fastwam_policy.btr_adapter import (
    ALOHA_TCP_LIBERO_FEATURE_SPACE,
    BTR_RISING_EDGE_TRIGGER_MODE,
    adapt_dual_arm_chunk,
    align_aloha_arm_chunk_to_libero,
    aloha_tcp_pose,
)
from experiments.robotwin.fastwam_policy.deploy_policy import WorldActionRobotWinPolicy
from experiments.robotwin.fastwam_policy.deploy_policy import _resize_rgb, _shift_rgb_image
from fastwam.btr_net import BTRNet, naive_blend


def _always_repair_net() -> BTRNet:
    net = BTRNet().eval()
    with torch.no_grad():
        for parameter in net.parameters():
            parameter.zero_()
        net.head.bias.copy_(torch.tensor([5.0, -5.0]))
    return net


def _never_repair_net() -> BTRNet:
    net = BTRNet().eval()
    with torch.no_grad():
        for parameter in net.parameters():
            parameter.zero_()
        net.head.bias.copy_(torch.tensor([-5.0, 5.0]))
    return net


def _dual_arm_chunk() -> tuple[np.ndarray, np.ndarray]:
    raw = np.zeros((8, 14), dtype=np.float32)
    prev = np.zeros(14, dtype=np.float32)
    raw[:, 0] = np.linspace(0.4, 0.8, raw.shape[0])
    raw[:, 7] = np.linspace(-0.4, -0.8, raw.shape[0])
    raw[:, 6] = 0.25
    raw[:, 13] = 0.75
    prev[6] = 0.25
    prev[13] = 0.75
    return raw, prev


def test_dual_arm_btr_repairs_each_arm_and_preserves_both_grippers() -> None:
    raw, prev = _dual_arm_chunk()
    adapted, records = adapt_dual_arm_chunk(
        raw,
        prev,
        method="btr",
        btr_net=_always_repair_net(),
        gate_thresh=0.33,
        gripper_safety_thresh=0.3,
    )

    assert [record["arm"] for record in records] == ["left", "right"]
    assert all(record["repaired"] == 1 for record in records)
    assert not np.array_equal(adapted[:, :6], raw[:, :6])
    assert not np.array_equal(adapted[:, 7:13], raw[:, 7:13])
    assert np.array_equal(adapted[:, 6], raw[:, 6])
    assert np.array_equal(adapted[:, 13], raw[:, 13])


def test_dual_arm_btr_safety_floor_is_independent_per_arm() -> None:
    raw, prev = _dual_arm_chunk()
    raw[:, 6] = 1.0
    adapted, records = adapt_dual_arm_chunk(
        raw,
        prev,
        method="btr",
        btr_net=_always_repair_net(),
        gate_thresh=0.33,
        gripper_safety_thresh=0.3,
    )

    left, right = records
    assert left["preserved_by_gripper_safety"] == 1
    assert left["repaired"] == 0
    assert right["preserved_by_gripper_safety"] == 0
    assert right["repaired"] == 1
    assert np.array_equal(adapted[:, :7], raw[:, :7])
    assert np.array_equal(adapted[:, 13], raw[:, 13])


def test_rising_edge_repairs_once_until_each_arm_rearms() -> None:
    raw, prev = _dual_arm_chunk()
    state = {"left": False, "right": False}
    kwargs = {
        "method": "btr",
        "btr_net": _always_repair_net(),
        "gate_thresh": 0.33,
        "gripper_safety_thresh": 0.3,
        "trigger_mode": BTR_RISING_EDGE_TRIGGER_MODE,
        "trigger_state": state,
    }

    first, first_records = adapt_dual_arm_chunk(raw, prev, **kwargs)
    second, second_records = adapt_dual_arm_chunk(raw, prev, **kwargs)

    assert all(record["repaired"] == 1 for record in first_records)
    assert all(record["gate_was_above_threshold"] == 0 for record in first_records)
    assert all(record["repaired"] == 0 for record in second_records)
    assert all(record["preserved_by_trigger_mode"] == 1 for record in second_records)
    assert not np.array_equal(first, raw)
    assert np.array_equal(second, raw)

    low_gate_kwargs = dict(kwargs)
    low_gate_kwargs["btr_net"] = _never_repair_net()
    low_gate, low_gate_records = adapt_dual_arm_chunk(raw, prev, **low_gate_kwargs)
    assert all(record["gate_above_threshold"] == 0 for record in low_gate_records)
    assert state == {"left": False, "right": False}
    assert np.array_equal(low_gate, raw)

    third, third_records = adapt_dual_arm_chunk(raw, prev, **kwargs)
    assert all(record["repaired"] == 1 for record in third_records)
    assert not np.array_equal(third, raw)


def test_rising_edge_requires_episode_local_state() -> None:
    raw, prev = _dual_arm_chunk()
    with pytest.raises(ValueError, match="episode-local trigger_state"):
        adapt_dual_arm_chunk(
            raw,
            prev,
            method="btr",
            btr_net=_always_repair_net(),
            gate_thresh=0.33,
            gripper_safety_thresh=0.3,
            trigger_mode=BTR_RISING_EDGE_TRIGGER_MODE,
        )


def test_baseline_records_features_without_changing_chunk() -> None:
    raw, prev = _dual_arm_chunk()
    adapted, records = adapt_dual_arm_chunk(
        raw,
        prev,
        method="none",
        btr_net=None,
        gate_thresh=0.33,
        gripper_safety_thresh=0.3,
    )

    assert np.array_equal(adapted, raw)
    assert len(records) == 2
    assert all(record["p_harmful"] is None for record in records)
    assert all(record["repaired"] == 0 for record in records)


class _RecordingTaskEnv:
    def __init__(self) -> None:
        self.actions = []

    def take_action(self, action, action_type):
        self.actions.append((np.asarray(action).copy(), action_type))


def test_policy_tracks_last_action_actually_sent_to_robotwin() -> None:
    policy = WorldActionRobotWinPolicy.__new__(WorldActionRobotWinPolicy)
    action = np.arange(14, dtype=np.float32)
    policy.pending_actions = deque([action.copy()])
    policy.previous_executed_action = None
    policy.last_executed_action = None
    policy.timing_enabled = False
    policy.step_count = 0
    env = _RecordingTaskEnv()

    policy.step(env, observation=None)

    assert len(env.actions) == 1
    assert env.actions[0][1] == "qpos"
    assert np.array_equal(policy.last_executed_action, action)
    assert policy.previous_executed_action is None
    assert policy.step_count == 1


def _quaternion_wxyz_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(quaternion, dtype=np.float64)
    w, x, y, z = np.array([w, x, y, z]) / np.linalg.norm(quaternion)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def test_aloha_fk_matches_recorded_robotwin_tcp() -> None:
    # This qpos/TCP pair is from an existing immutable RoboTwin replay snapshot.
    qpos = np.array(
        [-0.00172719, 0.00910768, 0.00751542, -0.0031094, 0.00363611, -0.0026379]
    )
    expected_tcp = np.array(
        [
            -0.29947882,
            -0.19362002,
            0.94282547,
            0.70175407,
            -0.00319961,
            0.00129961,
            0.71241091,
        ]
    )

    position, rotation = aloha_tcp_pose(qpos, arm="left")
    expected_rotation = _quaternion_wxyz_to_matrix(expected_tcp[3:])
    rotation_error = np.arccos(
        np.clip((np.trace(rotation.T @ expected_rotation) - 1.0) / 2.0, -1.0, 1.0)
    )

    assert np.linalg.norm(position - expected_tcp[:3]) < 5e-4
    assert rotation_error < 2e-3


def test_aloha_alignment_uses_two_actual_transitions_and_libero_gripper_sign() -> None:
    prev_prev = np.zeros(7, dtype=np.float32)
    prev = np.zeros(7, dtype=np.float32)
    raw = np.zeros((3, 7), dtype=np.float32)
    prev_prev[6] = 0.2
    prev[6] = 0.3
    raw[:, 6] = [0.4, 0.6, 0.8]

    aligned_raw, aligned_prev = align_aloha_arm_chunk_to_libero(
        raw,
        prev,
        prev_prev,
        arm="left",
    )

    np.testing.assert_allclose(aligned_prev[:6], 0.0, atol=1e-7)
    np.testing.assert_allclose(aligned_raw[:, :6], 0.0, atol=1e-7)
    assert aligned_prev[6] == pytest.approx(1.0)
    np.testing.assert_array_equal(aligned_raw[:, 6], [1.0, -1.0, -1.0])


def test_tcp_aligned_mode_does_not_fabricate_missing_previous_delta() -> None:
    raw, prev = _dual_arm_chunk()
    adapted, records = adapt_dual_arm_chunk(
        raw,
        prev,
        method="btr",
        btr_net=_always_repair_net(),
        gate_thresh=0.55,
        gripper_safety_thresh=0.3,
        feature_space=ALOHA_TCP_LIBERO_FEATURE_SPACE,
    )

    assert np.array_equal(adapted, raw)
    assert records == []


def test_tcp_aligned_gate_repairs_original_qpos_chunk_with_soft_blend() -> None:
    raw, prev = _dual_arm_chunk()
    prev_prev = prev.copy()
    prev_prev[0] = -0.01
    prev_prev[7] = 0.01
    net = _always_repair_net()
    adapted, records = adapt_dual_arm_chunk(
        raw,
        prev,
        prev_prev,
        method="btr",
        btr_net=net,
        gate_thresh=0.55,
        gripper_safety_thresh=0.3,
        feature_space=ALOHA_TCP_LIBERO_FEATURE_SPACE,
    )

    assert all(record["feature_space"] == ALOHA_TCP_LIBERO_FEATURE_SPACE for record in records)
    assert all(record["repaired"] == 1 for record in records)
    for record, (_, arm_slice, _) in zip(
        records,
        (("left", slice(0, 7), 6), ("right", slice(7, 14), 13)),
    ):
        raw_arm = raw[:, arm_slice]
        blend = naive_blend(raw_arm, prev[arm_slice], gripper_index=6)
        expected = raw_arm + float(record["gate"]) * (blend - raw_arm)
        np.testing.assert_allclose(adapted[:, arm_slice], expected, rtol=1e-6, atol=1e-7)
    assert np.array_equal(adapted[:, 6], raw[:, 6])
    assert np.array_equal(adapted[:, 13], raw[:, 13])


def _image_policy(*, pixels: int) -> WorldActionRobotWinPolicy:
    policy = WorldActionRobotWinPolicy.__new__(WorldActionRobotWinPolicy)
    policy.model = type(
        "_ImageModel", (), {"device": torch.device("cpu"), "torch_dtype": torch.float32}
    )()
    policy.observation_jitter_pixels = pixels
    policy._plan_index = 0
    policy._observation_jitter_seed = None
    policy._observation_jitter_rng = None
    policy._observation_jitter_trace = []
    policy._current_observation_jitter = None
    return policy


def _camera_observation() -> dict:
    base = np.arange(240 * 320 * 3, dtype=np.uint32).reshape(240, 320, 3)
    base = (base % 251).astype(np.uint8)
    return {
        "observation": {
            "head_camera": {"rgb": base},
            "left_camera": {"rgb": np.roll(base, 1, axis=0)},
            "right_camera": {"rgb": np.roll(base, 2, axis=1)},
        }
    }


def test_robotwin_observation_jitter_zero_is_original_image_path() -> None:
    policy = _image_policy(pixels=0)
    observation = _camera_observation()
    policy.configure_episode_observation_jitter(110000)

    actual = policy._build_robotwin_image_tensor(observation)

    obs = observation["observation"]
    head = _resize_rgb(obs["head_camera"]["rgb"], (320, 256))
    left = _resize_rgb(obs["left_camera"]["rgb"], (160, 128))
    right = _resize_rgb(obs["right_camera"]["rgb"], (160, 128))
    expected_image = np.concatenate((head, np.concatenate((left, right), axis=1)), axis=0)
    expected = torch.from_numpy(expected_image).permute(2, 0, 1).unsqueeze(0).float()
    expected = expected * (2.0 / 255.0) - 1.0

    assert torch.equal(actual, expected)
    metadata = policy.get_episode_observation_jitter_metadata()
    assert metadata["observation_jitter_pixels"] == 0
    assert metadata["observation_jitter_plan_count"] == 1
    assert all(
        value == 0
        for key, value in policy._observation_jitter_trace[0].items()
        if key.endswith(("_dx", "_dy"))
    )


def test_robotwin_observation_jitter_is_reproducible_and_seed_sensitive() -> None:
    observation = _camera_observation()

    first = _image_policy(pixels=8)
    first.configure_episode_observation_jitter(110123)
    first_images = [first._build_robotwin_image_tensor(observation) for _ in range(3)]

    repeated = _image_policy(pixels=8)
    repeated.configure_episode_observation_jitter(110123)
    repeated_images = [repeated._build_robotwin_image_tensor(observation) for _ in range(3)]

    different = _image_policy(pixels=8)
    different.configure_episode_observation_jitter(110124)
    different_images = [different._build_robotwin_image_tensor(observation) for _ in range(3)]

    assert first._observation_jitter_trace == repeated._observation_jitter_trace
    assert all(torch.equal(a, b) for a, b in zip(first_images, repeated_images))
    assert first._observation_jitter_trace != different._observation_jitter_trace
    assert any(not torch.equal(a, b) for a, b in zip(first_images, different_images))


def test_robotwin_shift_uses_edge_padding_without_mutating_input() -> None:
    image = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
    original = image.copy()
    shifted = _shift_rgb_image(image, dx=1, dy=-1)

    assert np.array_equal(image, original)
    assert shifted.shape == image.shape
    assert np.array_equal(shifted[-1, 1:], image[-1, :-1])
    assert np.array_equal(shifted[-1, 0], image[-1, 0])
    assert np.array_equal(shifted[:, 0], shifted[:, 1])
