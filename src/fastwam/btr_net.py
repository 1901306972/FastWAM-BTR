from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

BTR_HIDDEN = 128
BTR_DEPTH = 3
BTR_DROPOUT = 0.1
BTR_BLEND_STEPS = 5
BTR_GRIPPER_INDEX = 6
BTR_GATE_THRESH = 0.3
BTR_GRIPPER_SAFETY = 0.3
BTR_FEATURE_DIM = 5
BTR_OUTPUT_DIM = 2
BTR_PARAM_COUNT = 34050
BTR_NORM_EPS = 1e-6
BTR_FEATURE_NAMES = ("jump", "jerk", "dirconf", "gtrans", "ijerk")


@dataclass(frozen=True)
class BTRCorrectionInfo:
    p_harmful: float
    p_intentional: float
    gate: float
    gtrans: float
    repaired: bool
    preserved_by_gripper_safety: bool


def _canonical_gripper_index(gripper_index: int, action_dim: int) -> int:
    index = int(gripper_index)
    if index < 0:
        index += int(action_dim)
    if index < 0 or index >= int(action_dim):
        raise IndexError(f"gripper_index={gripper_index} out of range for action_dim={action_dim}")
    return index


def risk_features(
    raw: torch.Tensor,
    prev: torch.Tensor,
    gripper_index: int = BTR_GRIPPER_INDEX,
) -> torch.Tensor:
    """Compute [jump, jerk, dirconf, gtrans, ijerk] for a chunk boundary.

    raw is [T, D] or [B, T, D], prev is [D] or [B, D]. Values must be
    denormalized executable actions, after any simulator-specific gripper
    conversion.
    """
    if raw.ndim not in (2, 3):
        raise ValueError(f"raw must be [T,D] or [B,T,D], got {tuple(raw.shape)}")
    single = raw.ndim == 2
    if single:
        raw = raw.unsqueeze(0)
        prev = prev.unsqueeze(0)
    if prev.ndim != 2:
        raise ValueError(f"prev must be [D] or [B,D], got {tuple(prev.shape)}")
    if raw.shape[0] != prev.shape[0]:
        raise ValueError(f"batch mismatch: raw={tuple(raw.shape)} prev={tuple(prev.shape)}")
    if raw.shape[1] < 1:
        raise ValueError("raw chunk must have at least one action")
    if raw.shape[-1] != prev.shape[-1]:
        raise ValueError(f"action dim mismatch: raw={tuple(raw.shape)} prev={tuple(prev.shape)}")

    action_dim = int(raw.shape[-1])
    gidx = _canonical_gripper_index(gripper_index, action_dim)
    a0 = raw[:, 0, :]
    a1 = raw[:, 1, :] if raw.shape[1] > 1 else a0

    jump = torch.linalg.vector_norm(a0 - prev, dim=1, keepdim=True)
    jerk = torch.linalg.vector_norm(a1 - 2.0 * a0 + prev, dim=1, keepdim=True)
    d1 = a0 - prev
    d2 = a1 - a0
    denom = (
        torch.linalg.vector_norm(d1, dim=1, keepdim=True)
        * torch.linalg.vector_norm(d2, dim=1, keepdim=True)
        + 1e-6
    )
    cos = (d1 * d2).sum(dim=-1, keepdim=True) / denom
    dirconf = (1.0 - cos).clamp(-1.0, 3.0)
    gtrans = (a0[:, gidx : gidx + 1] - prev[:, gidx : gidx + 1]).abs()
    ijerk = torch.linalg.vector_norm(a1 - a0, dim=1, keepdim=True)
    features = torch.cat([jump, jerk, dirconf, gtrans, ijerk], dim=1)
    return features.squeeze(0) if single else features


def boundary_features_np(
    raw: np.ndarray,
    prev: np.ndarray,
    gripper_index: int = BTR_GRIPPER_INDEX,
) -> dict[str, float]:
    raw_t = torch.as_tensor(raw, dtype=torch.float32)
    prev_t = torch.as_tensor(prev, dtype=torch.float32)
    feat = risk_features(raw_t, prev_t, gripper_index=gripper_index).cpu().numpy()
    return {name: float(value) for name, value in zip(BTR_FEATURE_NAMES, feat)}


def naive_blend(
    raw: np.ndarray,
    prev: np.ndarray,
    blend_steps: int = BTR_BLEND_STEPS,
    gripper_index: int | None = BTR_GRIPPER_INDEX,
) -> np.ndarray:
    """Linearly blend the first K actions toward prev, preserving gripper."""
    raw_arr = np.asarray(raw)
    prev_arr = np.asarray(prev)
    if raw_arr.ndim != 2:
        raise ValueError(f"raw must be [T,D], got {raw_arr.shape}")
    if prev_arr.ndim != 1:
        raise ValueError(f"prev must be [D], got {prev_arr.shape}")
    if raw_arr.shape[-1] != prev_arr.shape[-1]:
        raise ValueError(f"action dim mismatch: raw={raw_arr.shape} prev={prev_arr.shape}")

    dtype = np.result_type(raw_arr.dtype, prev_arr.dtype, np.float32)
    blended = raw_arr.astype(dtype, copy=True)
    prev_cast = prev_arr.astype(dtype, copy=False)
    requested_steps = max(0, int(blend_steps))
    steps = min(requested_steps, int(blended.shape[0]))
    for idx in range(steps):
        weight = float(requested_steps - idx) / float(requested_steps)
        blended[idx] = (1.0 - weight) * blended[idx] + weight * prev_cast

    if gripper_index is not None and steps > 0:
        gidx = _canonical_gripper_index(int(gripper_index), int(blended.shape[-1]))
        blended[:steps, gidx] = raw_arr[:steps, gidx]
    return blended


class BTRNet(nn.Module):
    """Boundary Triage-and-Repair Network used by the v3d reproduction."""

    def __init__(
        self,
        hidden_dim: int = BTR_HIDDEN,
        depth: int = BTR_DEPTH,
        dropout: float = BTR_DROPOUT,
        gripper_index: int = BTR_GRIPPER_INDEX,
        blend_steps: int = BTR_BLEND_STEPS,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.depth = int(depth)
        self.dropout = float(dropout)
        self.gripper_index = int(gripper_index)
        self.blend_steps = int(blend_steps)

        layers: list[nn.Module] = []
        in_dim = BTR_FEATURE_DIM
        for _ in range(self.depth):
            layers.append(nn.Linear(in_dim, self.hidden_dim))
            layers.append(nn.SiLU())
            layers.append(nn.Dropout(self.dropout))
            in_dim = self.hidden_dim
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(in_dim, BTR_OUTPUT_DIM)
        nn.init.zeros_(self.head.bias)

        self.register_buffer("feat_mean", torch.zeros(BTR_FEATURE_DIM))
        self.register_buffer("feat_std", torch.ones(BTR_FEATURE_DIM))

    @property
    def num_params(self) -> int:
        return sum(param.numel() for param in self.parameters() if param.requires_grad)

    def config_dict(self) -> dict[str, Any]:
        return {
            "hidden_dim": self.hidden_dim,
            "depth": self.depth,
            "dropout": self.dropout,
            "gripper_index": self.gripper_index,
            "blend_steps": self.blend_steps,
            "feature_dim": BTR_FEATURE_DIM,
            "output_dim": BTR_OUTPUT_DIM,
        }

    def _normalize(self, features: torch.Tensor) -> torch.Tensor:
        # ``feat_std`` is the saved, stabilized denominator sigma + 1e-6.
        # Keeping that convention preserves compatibility with existing local
        # checkpoints while avoiding the former inference-time second epsilon.
        return (features - self.feat_mean) / self.feat_std

    def logits_from_features(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim == 1:
            features = features.unsqueeze(0)
        return self.head(self.trunk(self._normalize(features)))

    def triage(self, raw: torch.Tensor, prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        single = raw.ndim == 2
        features = risk_features(raw, prev, self.gripper_index)
        logits = self.logits_from_features(features)
        probs = torch.sigmoid(logits)
        p_harmful = probs[:, 0]
        p_intentional = probs[:, 1]
        if single:
            return p_harmful.squeeze(0), p_intentional.squeeze(0)
        return p_harmful, p_intentional

    @torch.no_grad()
    def correct(
        self,
        raw: torch.Tensor,
        prev: torch.Tensor,
        gate_thresh: float = BTR_GATE_THRESH,
        gripper_safety_thresh: float = BTR_GRIPPER_SAFETY,
    ) -> torch.Tensor:
        corrected, _ = self.correct_with_info(
            raw=raw,
            prev=prev,
            gate_thresh=gate_thresh,
            gripper_safety_thresh=gripper_safety_thresh,
        )
        return corrected

    @torch.no_grad()
    def correct_with_info(
        self,
        raw: torch.Tensor,
        prev: torch.Tensor,
        gate_thresh: float = BTR_GATE_THRESH,
        gripper_safety_thresh: float = BTR_GRIPPER_SAFETY,
    ) -> tuple[torch.Tensor, list[BTRCorrectionInfo]]:
        single = raw.ndim == 2
        raw_b = raw.unsqueeze(0) if single else raw
        prev_b = prev.unsqueeze(0) if single else prev

        p_harmful, p_intentional = self.triage(raw_b, prev_b)
        gate = p_harmful * (1.0 - p_intentional)
        gidx = _canonical_gripper_index(self.gripper_index, int(raw_b.shape[-1]))
        gtrans = (raw_b[:, 0, gidx] - prev_b[:, gidx]).abs()

        corrected = raw_b.clone()
        info: list[BTRCorrectionInfo] = []
        for batch_idx in range(raw_b.shape[0]):
            gate_value = float(gate[batch_idx].detach().cpu())
            gtrans_value = float(gtrans[batch_idx].detach().cpu())
            preserved_by_gripper = gtrans_value > float(gripper_safety_thresh)
            repaired = False
            if not preserved_by_gripper and gate_value > float(gate_thresh):
                blend_np = naive_blend(
                    raw_b[batch_idx].detach().cpu().numpy(),
                    prev_b[batch_idx].detach().cpu().numpy(),
                    blend_steps=self.blend_steps,
                    gripper_index=self.gripper_index,
                )
                blend = torch.as_tensor(blend_np, dtype=raw_b.dtype, device=raw_b.device)
                corrected[batch_idx] = raw_b[batch_idx] + gate[batch_idx] * (blend - raw_b[batch_idx])
                repaired = True
            info.append(
                BTRCorrectionInfo(
                    p_harmful=float(p_harmful[batch_idx].detach().cpu()),
                    p_intentional=float(p_intentional[batch_idx].detach().cpu()),
                    gate=gate_value,
                    gtrans=gtrans_value,
                    repaired=repaired,
                    preserved_by_gripper_safety=preserved_by_gripper,
                )
            )
        return (corrected.squeeze(0) if single else corrected), info

    def forward(self, raw: torch.Tensor, prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.triage(raw, prev)


def clone_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in state_dict.items()}


def build_checkpoint_payload(
    net: BTRNet,
    metrics: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "btr_state": clone_state_dict(net.state_dict()),
        "norm_stats": {
            "mean": net.feat_mean.detach().cpu().tolist(),
            "std": net.feat_std.detach().cpu().tolist(),
        },
        "config": net.config_dict(),
        "metrics": dict(metrics or {}),
    }
    if extra:
        payload.update(extra)
    return payload


def load_btr_net(path: str | Path, map_location: str | torch.device = "cpu") -> BTRNet:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    config = payload.get("config", {}) if isinstance(payload, dict) else {}
    net = BTRNet(
        hidden_dim=int(config.get("hidden_dim", BTR_HIDDEN)),
        depth=int(config.get("depth", BTR_DEPTH)),
        dropout=float(config.get("dropout", BTR_DROPOUT)),
        gripper_index=int(config.get("gripper_index", BTR_GRIPPER_INDEX)),
        blend_steps=int(config.get("blend_steps", BTR_BLEND_STEPS)),
    )
    if isinstance(payload, dict) and "btr_state" in payload:
        net.load_state_dict(payload["btr_state"], strict=True)
    elif isinstance(payload, dict):
        net.load_state_dict(payload, strict=True)
    else:
        raise ValueError(f"Unsupported BTR checkpoint payload type: {type(payload)}")

    if isinstance(payload, dict) and "norm_stats" in payload:
        stats = payload["norm_stats"]
        net.feat_mean.copy_(torch.as_tensor(stats["mean"], dtype=net.feat_mean.dtype))
        net.feat_std.copy_(torch.as_tensor(stats["std"], dtype=net.feat_std.dtype))
    net.eval()
    return net
