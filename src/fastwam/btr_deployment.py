"""Exact NumPy boundary for the deployed Torch BTR correction operator."""

from __future__ import annotations

import numpy as np
import torch

from fastwam.btr_net import (
    BTR_GATE_THRESH,
    BTR_GRIPPER_SAFETY,
    BTRCorrectionInfo,
    BTRNet,
)


OPERATOR_ID = "fastwam.btr_deployment.correct_chunk_np.v1"


def correct_chunk_np(
    net: BTRNet,
    raw: np.ndarray,
    prev: np.ndarray,
    *,
    gate_thresh: float = BTR_GATE_THRESH,
    gripper_safety_thresh: float = BTR_GRIPPER_SAFETY,
) -> tuple[np.ndarray, BTRCorrectionInfo]:
    """Run exactly the NumPy-to-Torch conversion used by LIBERO deployment."""

    raw_arr = np.asarray(raw)
    prev_arr = np.asarray(prev)
    if raw_arr.ndim != 2 or prev_arr.ndim != 1:
        raise ValueError(
            f"Expected raw [T,D] and prev [D], got {raw_arr.shape} and {prev_arr.shape}"
        )
    if raw_arr.shape[-1] != prev_arr.shape[-1]:
        raise ValueError(
            f"Action dim mismatch: raw={raw_arr.shape} prev={prev_arr.shape}"
        )
    corrected_t, infos = net.correct_with_info(
        torch.as_tensor(raw_arr, dtype=torch.float32),
        torch.as_tensor(prev_arr, dtype=torch.float32),
        gate_thresh=float(gate_thresh),
        gripper_safety_thresh=float(gripper_safety_thresh),
    )
    if len(infos) != 1:
        raise RuntimeError(f"Expected one BTR correction receipt, got {len(infos)}")
    corrected = corrected_t.detach().cpu().numpy().astype(raw_arr.dtype, copy=False)
    return corrected, infos[0]
