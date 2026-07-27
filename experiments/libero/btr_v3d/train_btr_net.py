#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fastwam.btr_net import (  # noqa: E402
    BTR_FEATURE_NAMES,
    BTR_GATE_THRESH,
    BTR_NORM_EPS,
    BTR_PARAM_COUNT,
    BTRNet,
    build_checkpoint_payload,
)


def _read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No rows in dataset: {path}")
    return rows


def _as_array(rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    features = np.asarray(
        [[float(row[name]) for name in BTR_FEATURE_NAMES] for row in rows],
        dtype=np.float32,
    )
    labels = np.asarray(
        [[float(row["harmful"]), float(row["intentional"])] for row in rows],
        dtype=np.float32,
    )
    if not np.isfinite(features).all() or not np.isfinite(labels).all():
        raise ValueError("Dataset contains non-finite features or labels.")
    return features, labels


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _portable_path(path: Path) -> str:
    """Store project artifacts as portable paths when possible."""
    resolved = path.expanduser().resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def _require_metadata(rows: list[dict[str, Any]], names: tuple[str, ...]) -> None:
    if not all(name in rows[0] for name in names) or not all(
        all(str(row.get(name, "")).strip() != "" for name in names)
        for row in rows
    ):
        raise ValueError(f"Complete metadata columns are required: {names}")


def _task_keys(rows: list[dict[str, Any]]) -> set[tuple[str, str]]:
    _require_metadata(rows, ("suite", "task"))
    return {(str(row["suite"]), str(row["task"])) for row in rows}


def _assert_external_development_is_disjoint(
    train_rows: list[dict[str, Any]], development_rows: list[dict[str, Any]]
) -> None:
    overlap = sorted(_task_keys(train_rows) & _task_keys(development_rows))
    if overlap:
        raise ValueError(
            "Training and development CSVs overlap by task: "
            + ", ".join(f"{suite}:{task}" for suite, task in overlap)
        )


def _filter_source(
    rows: list[dict[str, Any]], source_filter: str
) -> list[dict[str, Any]]:
    if source_filter == "all":
        selected = list(rows)
    else:
        selected = [row for row in rows if str(row.get("source")) == source_filter]
    if not selected:
        raise ValueError(f"No training rows remain after source_filter={source_filter!r}")
    return selected


def _split_indices(
    rows: list[dict[str, Any]],
    seed: int,
    train_fraction: float,
    split_mode: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Legacy single-CSV split used only when no external development CSV is given."""
    rng = np.random.RandomState(seed)
    n_rows = len(rows)

    if split_mode == "task":
        _require_metadata(rows, ("suite", "task"))
        by_suite: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for row in rows:
            key = (str(row["suite"]), str(row["task"]))
            if key not in by_suite[key[0]]:
                by_suite[key[0]].append(key)

        train_groups: set[tuple[str, str]] = set()
        val_groups: set[tuple[str, str]] = set()
        for suite in sorted(by_suite):
            groups = sorted(by_suite[suite])
            rng.shuffle(groups)
            if len(groups) < 2:
                raise ValueError(
                    f"task split needs at least two tasks per suite; {suite} has {len(groups)}"
                )
            n_train = int(round(train_fraction * len(groups)))
            n_train = min(max(n_train, 1), len(groups) - 1)
            train_groups.update(groups[:n_train])
            val_groups.update(groups[n_train:])

        train_idx = [
            idx
            for idx, row in enumerate(rows)
            if (str(row["suite"]), str(row["task"])) in train_groups
        ]
        val_idx = [
            idx
            for idx, row in enumerate(rows)
            if (str(row["suite"]), str(row["task"])) in val_groups
        ]
        split_info = {
            "mode": split_mode,
            "train_groups": [list(key) for key in sorted(train_groups)],
            "val_groups": [list(key) for key in sorted(val_groups)],
        }
    elif split_mode == "trial":
        _require_metadata(rows, ("suite", "task", "trial"))
        grouped: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        for row in rows:
            key = (str(row["suite"]), str(row["task"]), str(row["trial"]))
            source = str(row.get("source", "unknown"))
            if key not in grouped[source]:
                grouped[source].append(key)

        train_groups: set[tuple[str, str, str]] = set()
        val_groups: set[tuple[str, str, str]] = set()
        for source in sorted(grouped):
            groups = sorted(grouped[source])
            rng.shuffle(groups)
            if len(groups) == 1:
                train_groups.update(groups)
                continue
            n_train = int(round(train_fraction * len(groups)))
            n_train = min(max(n_train, 1), len(groups) - 1)
            train_groups.update(groups[:n_train])
            val_groups.update(groups[n_train:])

        train_idx = [
            idx
            for idx, row in enumerate(rows)
            if (str(row["suite"]), str(row["task"]), str(row["trial"]))
            in train_groups
        ]
        val_idx = [
            idx
            for idx, row in enumerate(rows)
            if (str(row["suite"]), str(row["task"]), str(row["trial"]))
            in val_groups
        ]
        split_info = {
            "mode": split_mode,
            "n_train_groups": len(train_groups),
            "n_val_groups": len(val_groups),
        }
    elif split_mode == "source":
        grouped_rows: dict[str, list[int]] = defaultdict(list)
        for idx, row in enumerate(rows):
            grouped_rows[str(row.get("source", "unknown"))].append(idx)
        train_idx = []
        val_idx = []
        for source in sorted(grouped_rows):
            indices = list(grouped_rows[source])
            rng.shuffle(indices)
            if len(indices) == 1:
                train_idx.extend(indices)
                continue
            n_train = int(round(train_fraction * len(indices)))
            n_train = min(max(n_train, 1), len(indices) - 1)
            train_idx.extend(indices[:n_train])
            val_idx.extend(indices[n_train:])
        split_info = {
            "mode": split_mode,
            "sources": {
                key: len(value) for key, value in sorted(grouped_rows.items())
            },
        }
    else:
        raise ValueError(f"Unknown split_mode={split_mode!r}")

    if len(val_idx) == 0 and n_rows > 1:
        raise ValueError(f"Validation split is empty for split_mode={split_mode!r}")
    return (
        np.asarray(train_idx, dtype=np.int64),
        np.asarray(val_idx, dtype=np.int64),
        split_info,
    )


def _binary_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_score = np.asarray(y_score, dtype=np.float64)
    positives = y_true == 1
    negatives = y_true == 0
    n_pos = int(positives.sum())
    n_neg = int(negatives.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(y_score)
    sorted_scores = y_score[order]
    ranks = np.empty_like(sorted_scores, dtype=np.float64)
    start = 0
    while start < len(sorted_scores):
        end = start + 1
        while end < len(sorted_scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[start:end] = 0.5 * (start + 1 + end)
        start = end
    original_ranks = np.empty_like(ranks)
    original_ranks[order] = ranks
    sum_pos = original_ranks[positives].sum()
    return float(
        (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    )


def _gate_metrics(
    labels: np.ndarray, probs: np.ndarray, threshold: float
) -> dict[str, Any]:
    y_true = labels[:, 0].astype(bool)
    gate = probs[:, 0] * (1.0 - probs[:, 1])
    pred = gate > float(threshold)
    tp = int(np.logical_and(pred, y_true).sum())
    fp = int(np.logical_and(pred, ~y_true).sum())
    fn = int(np.logical_and(~pred, y_true).sum())
    tn = int(np.logical_and(~pred, ~y_true).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    return {
        "n": int(len(labels)),
        "n_harmful": int(labels[:, 0].sum()),
        "n_intentional": int(labels[:, 1].sum()),
        "auc_harmful": _binary_auc(labels[:, 0], probs[:, 0]),
        "auc_gate": _binary_auc(labels[:, 0], gate),
        "auc_intentional": _binary_auc(labels[:, 1], probs[:, 1]),
        "trigger_rate": float(pred.mean()),
        "gate_mean": float(gate.mean()),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def _group_metrics(
    rows: list[dict[str, Any]],
    labels: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    field: str,
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[str(row.get(field, "unknown"))].append(index)
    return {
        name: _gate_metrics(labels[indices], probs[indices], threshold)
        for name, indices in sorted(groups.items())
    }


def _macro_source_metric(
    rows: list[dict[str, Any]],
    labels: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    metric: str,
) -> float:
    grouped = _group_metrics(rows, labels, probs, threshold, "source")
    return float(np.mean([values[metric] for values in grouped.values()]))


def _selection_score(
    rows: list[dict[str, Any]],
    labels: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    metric: str,
) -> float:
    observed = _gate_metrics(labels, probs, threshold)
    if metric == "macro_source_auc_gate":
        return _macro_source_metric(
            rows, labels, probs, threshold, metric="auc_gate"
        )
    return float(observed[metric])


def _select_threshold(
    rows: list[dict[str, Any]],
    labels: np.ndarray,
    probs: np.ndarray,
    thresholds: tuple[float, ...],
    metric: str,
) -> tuple[float, float, list[dict[str, Any]]]:
    if not thresholds:
        raise ValueError("threshold_values must contain at least one value")
    sweep: list[dict[str, Any]] = []
    best_rank: tuple[float, float, float] | None = None
    best_threshold = float(thresholds[0])
    best_score = -math.inf
    for threshold in sorted(set(float(value) for value in thresholds)):
        if threshold < 0.0 or threshold > 1.0:
            raise ValueError(f"Invalid gate threshold: {threshold}")
        observed = _gate_metrics(labels, probs, threshold)
        if metric == "macro_source_f1":
            score = _macro_source_metric(
                rows, labels, probs, threshold, metric="f1"
            )
        else:
            score = float(observed[metric])
        sweep.append({"threshold": threshold, "selection_score": score, **observed})
        # Equal scores prefer the lower trigger rate and then the higher threshold.
        rank = (float(score), -float(observed["trigger_rate"]), threshold)
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_threshold = threshold
            best_score = float(score)
    return best_threshold, best_score, sweep


def _hierarchical_episode_probabilities(
    level_keys: list[tuple[str, ...]], episode_ids: list[str]
) -> np.ndarray:
    """Give equal mass to each observed child at every declared level."""

    if not level_keys or len(level_keys) != len(episode_ids):
        raise ValueError("Hierarchical sampler requires one level key per row")
    n_levels = len(level_keys[0])
    if n_levels == 0 or any(len(key) != n_levels for key in level_keys):
        raise ValueError("Hierarchical sampler level keys must have fixed width")

    row_keys = [(*key, episode_id) for key, episode_id in zip(level_keys, episode_ids)]
    rows_per_episode = Counter(row_keys)
    episode_keys = sorted(set(row_keys))
    children: list[dict[tuple[str, ...], set[str]]] = [
        defaultdict(set) for _ in range(n_levels)
    ]
    for episode_key in episode_keys:
        for level in range(n_levels):
            children[level][episode_key[:level]].add(episode_key[level])
    episodes_per_leaf = Counter(key[:n_levels] for key in episode_keys)

    probability = np.asarray(
        [
            1.0
            / (
                math.prod(
                    len(children[level][key[:level]])
                    for level in range(n_levels)
                )
                * episodes_per_leaf[key[:n_levels]]
                * rows_per_episode[key]
            )
            for key in row_keys
        ],
        dtype=np.float64,
    )
    return probability / probability.sum()


def _sampling_probabilities(
    rows: list[dict[str, Any]], mode: str
) -> np.ndarray | None:
    if mode == "row_uniform":
        return None
    _require_metadata(rows, ("source", "suite", "task", "trial"))
    episode_keys = [
        (
            str(row["source"]),
            str(row["suite"]),
            str(row["task"]),
            str(row["trial"]),
        )
        for row in rows
    ]
    rows_per_episode = Counter(episode_keys)
    episodes = sorted(set(episode_keys))
    if mode == "episode_balanced":
        probability = np.asarray(
            [1.0 / (len(episodes) * rows_per_episode[key]) for key in episode_keys],
            dtype=np.float64,
        )
    elif mode == "source_episode_balanced":
        episodes_per_source = Counter(key[0] for key in episodes)
        sources = sorted(episodes_per_source)
        probability = np.asarray(
            [
                1.0
                / (
                    len(sources)
                    * episodes_per_source[key[0]]
                    * rows_per_episode[key]
                )
                for key in episode_keys
            ],
            dtype=np.float64,
        )
    elif mode == "condition_suite_task_outcome_episode_balanced":
        _require_metadata(rows, ("condition", "ep_success", "episode_id"))
        hierarchy_keys = [
            (
                str(row["condition"]),
                str(row["suite"]),
                str(row["task"]),
                str(int(float(row["ep_success"]))),
                str(row["episode_id"]),
            )
            for row in rows
        ]
        rows_per_hierarchical_episode = Counter(hierarchy_keys)
        hierarchical_episodes = sorted(set(hierarchy_keys))
        conditions = sorted({key[0] for key in hierarchical_episodes})
        suites_by_condition = {
            condition: sorted(
                {key[1] for key in hierarchical_episodes if key[0] == condition}
            )
            for condition in conditions
        }
        tasks_by_condition_suite = {
            (condition, suite): sorted(
                {
                    key[2]
                    for key in hierarchical_episodes
                    if key[:2] == (condition, suite)
                }
            )
            for condition in conditions
            for suite in suites_by_condition[condition]
        }
        outcomes_by_condition_suite_task = {
            (condition, suite, task): sorted(
                {
                    key[3]
                    for key in hierarchical_episodes
                    if key[:3] == (condition, suite, task)
                }
            )
            for condition in conditions
            for suite in suites_by_condition[condition]
            for task in tasks_by_condition_suite[(condition, suite)]
        }
        episodes_per_leaf = Counter(key[:4] for key in hierarchical_episodes)

        probability = np.asarray(
            [
                1.0
                / (
                    len(conditions)
                    * len(suites_by_condition[key[0]])
                    * len(tasks_by_condition_suite[key[:2]])
                    * len(outcomes_by_condition_suite_task[key[:3]])
                    * episodes_per_leaf[key[:4]]
                    * rows_per_hierarchical_episode[key]
                )
                for key in hierarchy_keys
            ],
            dtype=np.float64,
        )
    elif mode in {
        "suite_task_condition_outcome_episode_balanced",
        "suite_task_condition_episode_balanced",
        "suite_task_regime_condition_episode_balanced",
    }:
        _require_metadata(rows, ("condition", "ep_success", "episode_id"))
        if mode == "suite_task_condition_outcome_episode_balanced":
            level_keys = [
                (
                    str(row["suite"]),
                    str(row["task"]),
                    str(row["condition"]),
                    str(int(float(row["ep_success"]))),
                )
                for row in rows
            ]
        elif mode == "suite_task_condition_episode_balanced":
            level_keys = [
                (
                    str(row["suite"]),
                    str(row["task"]),
                    str(row["condition"]),
                )
                for row in rows
            ]
        else:
            regimes: list[str] = []
            for row in rows:
                source = str(row["source"])
                if source.startswith("clean"):
                    regimes.append("clean")
                elif source.startswith("stress"):
                    regimes.append("stress")
                else:
                    raise ValueError(
                        "Regime-balanced sampling requires clean/stress source metadata"
                    )
            level_keys = [
                (
                    str(row["suite"]),
                    str(row["task"]),
                    regime,
                    str(row["condition"]),
                )
                for row, regime in zip(rows, regimes)
            ]
        return _hierarchical_episode_probabilities(
            level_keys,
            [str(row["episode_id"]) for row in rows],
        )
    else:
        raise ValueError(f"Unknown sampling_mode={mode!r}")
    return probability / probability.sum()


def _distribution_weights(
    n_rows: int,
    sample_probability: np.ndarray | None,
    basis: str,
) -> np.ndarray:
    if n_rows <= 0:
        raise ValueError("Cannot fit statistics from an empty training split.")
    if basis == "raw_rows" or sample_probability is None:
        return np.full(n_rows, 1.0 / n_rows, dtype=np.float64)
    if basis != "effective_sampler":
        raise ValueError(f"Unknown distribution basis={basis!r}")
    weights = np.asarray(sample_probability, dtype=np.float64)
    if weights.shape != (n_rows,) or not np.isfinite(weights).all():
        raise ValueError("Sampling probabilities do not match the training split.")
    total = float(weights.sum())
    if total <= 0.0 or np.any(weights < 0.0):
        raise ValueError("Sampling probabilities must be finite and non-negative.")
    return weights / total


def _fit_training_distribution(
    features: np.ndarray,
    labels: np.ndarray,
    train_idx: np.ndarray,
    sample_probability: np.ndarray | None,
    *,
    normalization_basis: str,
    class_weight_basis: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Fit normalization and BCE weights against declared row distributions."""

    train_features = features[train_idx]
    train_labels = labels[train_idx]
    effective_weights = _distribution_weights(
        len(train_idx), sample_probability, "effective_sampler"
    )
    normalization_weights = _distribution_weights(
        len(train_idx), sample_probability, normalization_basis
    )
    class_weights = _distribution_weights(
        len(train_idx), sample_probability, class_weight_basis
    )

    if normalization_basis == "raw_rows" or sample_probability is None:
        feat_mean = train_features.mean(axis=0)
        feat_std = train_features.std(axis=0) + BTR_NORM_EPS
    else:
        feature64 = train_features.astype(np.float64, copy=False)
        feat_mean64 = np.sum(normalization_weights[:, None] * feature64, axis=0)
        variance64 = np.sum(
            normalization_weights[:, None] * (feature64 - feat_mean64) ** 2,
            axis=0,
        )
        feat_mean = feat_mean64.astype(np.float32)
        feat_std = (np.sqrt(variance64) + BTR_NORM_EPS).astype(np.float32)

    raw_positive_rate = train_labels.mean(axis=0, dtype=np.float64)
    effective_positive_rate = np.sum(
        effective_weights[:, None] * train_labels, axis=0
    )
    fitted_positive_rate = np.sum(class_weights[:, None] * train_labels, axis=0)
    positive_floor = np.finfo(np.float32).eps
    pos_weight = np.maximum(
        (1.0 - fitted_positive_rate)
        / np.maximum(fitted_positive_rate, positive_floor),
        1.0,
    ).astype(np.float32)
    report = {
        "normalization_basis": normalization_basis,
        "class_weight_basis": class_weight_basis,
        "raw_positive_rate": raw_positive_rate.tolist(),
        "effective_sampler_positive_rate": effective_positive_rate.tolist(),
        "class_weight_positive_rate": fitted_positive_rate.tolist(),
        "pos_weight": pos_weight.tolist(),
        "feat_mean": np.asarray(feat_mean, dtype=np.float64).tolist(),
        "feat_std": np.asarray(feat_std, dtype=np.float64).tolist(),
    }
    return feat_mean, feat_std, pos_weight, report


def train_btr_net(
    data_csv: Path | None,
    output_path: Path,
    metrics_path: Path | None,
    *,
    epochs: int,
    lr: float,
    batch_size: int,
    seed: int,
    split_seed: int,
    train_fraction: float,
    split_mode: str,
    selection_metric: str,
    train_data_csv: Path | None = None,
    development_data_csv: Path | None = None,
    source_filter: str = "all",
    sampling_mode: str = "row_uniform",
    normalization_basis: str = "raw_rows",
    class_weight_basis: str = "raw_rows",
    threshold_values: tuple[float, ...] = (BTR_GATE_THRESH,),
    threshold_selection_metric: str = "f1",
    device: str = "cpu",
) -> dict[str, Any]:
    """Train BTR while keeping an external development CSV parameter-free.

    ``data_csv`` retains the historical single-CSV API for tests and release
    diagnostics. Formal P2 runs must pass ``train_data_csv`` and
    ``development_data_csv`` so no development row can fit parameters or
    normalization statistics.
    """
    if data_csv is not None and train_data_csv is not None:
        raise ValueError("Pass either data_csv or train_data_csv, not both.")
    effective_train_path = train_data_csv if train_data_csv is not None else data_csv
    if effective_train_path is None:
        raise ValueError("A training CSV is required.")

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = np.random.RandomState(seed)

    raw_train_rows = _read_rows(effective_train_path)
    train_rows = _filter_source(raw_train_rows, source_filter)
    features, labels = _as_array(train_rows)

    external_development = development_data_csv is not None
    if external_development:
        development_rows = _read_rows(development_data_csv)
        _assert_external_development_is_disjoint(raw_train_rows, development_rows)
        development_features, development_labels = _as_array(development_rows)
        train_idx = np.arange(len(train_rows), dtype=np.int64)
        val_idx = np.arange(len(development_rows), dtype=np.int64)
        split_info: dict[str, Any] = {
            "mode": "external_development",
            "train_tasks": [list(key) for key in sorted(_task_keys(raw_train_rows))],
            "development_tasks": [
                list(key) for key in sorted(_task_keys(development_rows))
            ],
        }
    else:
        train_idx, val_idx, split_info = _split_indices(
            train_rows,
            seed=split_seed,
            train_fraction=train_fraction,
            split_mode=split_mode,
        )
        if len(val_idx) == 0:
            val_idx = train_idx.copy()
        development_rows = [train_rows[index] for index in val_idx]
        development_features = features[val_idx]
        development_labels = labels[val_idx]

    if len(train_idx) == 0:
        raise ValueError("Training split is empty.")

    sampled_rows = [train_rows[index] for index in train_idx]
    sample_probability = _sampling_probabilities(sampled_rows, sampling_mode)
    feat_mean, feat_std, pos_weight_np, distribution_report = (
        _fit_training_distribution(
            features,
            labels,
            train_idx,
            sample_probability,
            normalization_basis=normalization_basis,
            class_weight_basis=class_weight_basis,
        )
    )

    torch_device = torch.device(device)
    if torch_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but unavailable: {device}")
    x_t = torch.as_tensor(features, dtype=torch.float32, device=torch_device)
    y_t = torch.as_tensor(labels, dtype=torch.float32, device=torch_device)
    development_x_t = torch.as_tensor(
        development_features, dtype=torch.float32, device=torch_device
    )

    pos_weight = torch.as_tensor(
        pos_weight_np, dtype=torch.float32, device=torch_device
    )

    net = BTRNet()
    if net.num_params != BTR_PARAM_COUNT:
        raise AssertionError(
            f"BTR param count mismatch: {net.num_params} != {BTR_PARAM_COUNT}"
        )
    net.feat_mean.copy_(torch.as_tensor(feat_mean, dtype=net.feat_mean.dtype))
    net.feat_std.copy_(torch.as_tensor(feat_std, dtype=net.feat_std.dtype))
    net.to(torch_device)

    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(int(epochs), 1)
    )
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_score = -math.inf
    best_payload: dict[str, Any] | None = None
    best_development_probs: np.ndarray | None = None
    history: list[dict[str, Any]] = []

    print(
        "[train_btr] train={train} development={development} harmful={harmful} "
        "intentional={intentional} source_filter={source_filter} sampler={sampler} "
        "normalization={normalization} class_weight={class_weight} "
        "pos_weight={pw} params={params} device={device}".format(
            train=len(train_idx),
            development=len(development_rows),
            harmful=int(labels[train_idx, 0].sum()),
            intentional=int(labels[train_idx, 1].sum()),
            source_filter=source_filter,
            sampler=sampling_mode,
            normalization=normalization_basis,
            class_weight=class_weight_basis,
            pw=[float(value) for value in pos_weight.detach().cpu().tolist()],
            params=net.num_params,
            device=torch_device,
        )
    )

    for epoch in range(int(epochs)):
        net.train()
        if sample_probability is None:
            epoch_indices = rng.permutation(train_idx)
        else:
            sampled_positions = rng.choice(
                len(train_idx),
                size=len(train_idx),
                replace=True,
                p=sample_probability,
            )
            epoch_indices = train_idx[sampled_positions]
        for start in range(0, len(epoch_indices), int(batch_size)):
            idx = epoch_indices[start : start + int(batch_size)]
            logits = net.logits_from_features(x_t[idx])
            loss = loss_fn(logits, y_t[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scheduler.step()

        net.eval()
        with torch.no_grad():
            development_probs = torch.sigmoid(
                net.logits_from_features(development_x_t)
            ).cpu().numpy()
        development_metrics = _gate_metrics(
            development_labels, development_probs, threshold=BTR_GATE_THRESH
        )
        selection_score = _selection_score(
            development_rows,
            development_labels,
            development_probs,
            BTR_GATE_THRESH,
            selection_metric,
        )
        if epoch % 50 == 0 or epoch == int(epochs) - 1:
            print(
                f"  epoch={epoch:04d} harmful_auc={development_metrics['auc_harmful']:.3f} "
                f"gate_auc={development_metrics['auc_gate']:.3f} "
                f"selection={selection_score:.3f} "
                f"trigger={development_metrics['trigger_rate']:.3f} "
                f"f1={development_metrics['f1']:.3f}",
                flush=True,
            )
        history.append(
            {"epoch": epoch, "selection_score": selection_score, **development_metrics}
        )

        if selection_score > best_score or best_payload is None:
            best_score = selection_score
            metrics = {
                "epoch": int(epoch),
                "selection_metric": selection_metric,
                "selection_score": float(selection_score),
                "val_auc_harmful": float(development_metrics["auc_harmful"]),
                "val_auc_gate": float(development_metrics["auc_gate"]),
                "val_auc_intentional": float(
                    development_metrics["auc_intentional"]
                ),
                "trigger_rate_val_at_0_3": float(
                    development_metrics["trigger_rate"]
                ),
                "f1_val_at_0_3": float(development_metrics["f1"]),
                "n_train": int(len(train_idx)),
                "n_development": int(len(development_rows)),
                "n_harmful_train": int(labels[train_idx, 0].sum()),
                "n_intentional_train": int(labels[train_idx, 1].sum()),
                "num_params": int(net.num_params),
            }
            best_payload = build_checkpoint_payload(
                net,
                metrics=metrics,
                extra={
                    "train_indices": train_idx.tolist(),
                    "val_indices": val_idx.tolist(),
                    "split": split_info,
                    "feature_names": list(BTR_FEATURE_NAMES),
                    "training_data": {
                        "path": _portable_path(effective_train_path),
                        "sha256": _sha256(effective_train_path),
                        "source_filter": source_filter,
                        "source_counts_after_filter": dict(
                            sorted(
                                Counter(
                                    str(row.get("source", "unknown"))
                                    for row in train_rows
                                ).items()
                            )
                        ),
                    },
                    "development_data": (
                        {
                            "path": _portable_path(development_data_csv),
                            "sha256": _sha256(development_data_csv),
                        }
                        if development_data_csv is not None
                        else {"mode": "internal_split"}
                    ),
                    "training_config": {
                        "sampling_mode": sampling_mode,
                        "normalization_basis": normalization_basis,
                        "class_weight_basis": class_weight_basis,
                        "model_seed": int(seed),
                        "split_seed": int(split_seed),
                        "epochs": int(epochs),
                        "lr": float(lr),
                        "batch_size": int(batch_size),
                        "device": str(torch_device),
                    },
                    "training_distribution": distribution_report,
                },
            )
            best_development_probs = development_probs.copy()

    assert best_payload is not None and best_development_probs is not None
    selected_threshold, threshold_score, threshold_sweep = _select_threshold(
        development_rows,
        development_labels,
        best_development_probs,
        thresholds=threshold_values,
        metric=threshold_selection_metric,
    )
    selected_metrics = _gate_metrics(
        development_labels, best_development_probs, selected_threshold
    )
    development_report = {
        "selected_gate_threshold": float(selected_threshold),
        "threshold_selection_metric": threshold_selection_metric,
        "threshold_selection_score": float(threshold_score),
        "overall": selected_metrics,
        "by_source": _group_metrics(
            development_rows,
            development_labels,
            best_development_probs,
            selected_threshold,
            "source",
        ),
        "by_suite": _group_metrics(
            development_rows,
            development_labels,
            best_development_probs,
            selected_threshold,
            "suite",
        ),
        "threshold_sweep": threshold_sweep,
    }
    best_payload["metrics"].update(
        {
            "selected_gate_threshold": float(selected_threshold),
            "threshold_selection_metric": threshold_selection_metric,
            "threshold_selection_score": float(threshold_score),
            "trigger_rate_val_selected": float(selected_metrics["trigger_rate"]),
            "f1_val_selected": float(selected_metrics["f1"]),
        }
    )
    best_payload["development_report"] = development_report

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_payload, output_path)

    summary = {
        "data_csv": _portable_path(effective_train_path),
        "data_sha256": _sha256(effective_train_path),
        "train_data_csv": _portable_path(effective_train_path),
        "train_data_sha256": _sha256(effective_train_path),
        "development_data_csv": (
            _portable_path(development_data_csv)
            if development_data_csv is not None
            else None
        ),
        "development_data_sha256": (
            _sha256(development_data_csv)
            if development_data_csv is not None
            else None
        ),
        "output_path": _portable_path(output_path),
        "model_seed": int(seed),
        "split_seed": int(split_seed),
        "split": split_info,
        "source_filter": source_filter,
        "sampling_mode": sampling_mode,
        "normalization_basis": normalization_basis,
        "class_weight_basis": class_weight_basis,
        "training_distribution": distribution_report,
        "best_metrics": best_payload["metrics"],
        "development_report": development_report,
        "history": history,
    }
    if metrics_path is not None:
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"[train_btr] saved {output_path} "
        f"best_{selection_metric}={best_score:.3f} "
        f"selected_gate_threshold={selected_threshold:.3f}"
    )
    return summary


def _parse_threshold_values(value: str) -> tuple[float, ...]:
    values = tuple(float(item) for item in value.split(",") if item.strip())
    if not values:
        raise argparse.ArgumentTypeError("At least one threshold is required.")
    if any(item < 0.0 or item > 1.0 for item in values):
        raise argparse.ArgumentTypeError("Thresholds must be between zero and one.")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BTR-Net v3d.")
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Legacy single-CSV mode; formal P2 must use --train-data/--development-data.",
    )
    parser.add_argument("--train-data", type=Path, default=None)
    parser.add_argument("--development-data", type=Path, default=None)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--metrics-output", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--split-seed",
        type=int,
        default=0,
        help="Used only by legacy single-CSV mode.",
    )
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument(
        "--split-mode",
        choices=("task", "trial", "source"),
        default="task",
        help="Used only by legacy single-CSV mode.",
    )
    parser.add_argument(
        "--selection-metric",
        choices=("auc_gate", "auc_harmful", "f1", "macro_source_auc_gate"),
        default="auc_gate",
    )
    parser.add_argument(
        "--source-filter",
        choices=("all", "clean_outcome", "stress_outcome"),
        default="all",
    )
    parser.add_argument(
        "--sampling-mode",
        choices=(
            "row_uniform",
            "episode_balanced",
            "source_episode_balanced",
            "condition_suite_task_outcome_episode_balanced",
            "suite_task_condition_outcome_episode_balanced",
            "suite_task_condition_episode_balanced",
            "suite_task_regime_condition_episode_balanced",
        ),
        default="row_uniform",
    )
    parser.add_argument(
        "--normalization-basis",
        choices=("raw_rows", "effective_sampler"),
        default="raw_rows",
        help="Distribution used to fit feature mean/std.",
    )
    parser.add_argument(
        "--class-weight-basis",
        choices=("raw_rows", "effective_sampler"),
        default="raw_rows",
        help="Distribution used to fit per-head BCE positive weights.",
    )
    parser.add_argument(
        "--thresholds",
        type=_parse_threshold_values,
        default=(BTR_GATE_THRESH,),
        help="Comma-separated development-only global gate threshold grid.",
    )
    parser.add_argument(
        "--threshold-selection-metric",
        choices=("f1", "macro_source_f1"),
        default="f1",
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    if args.data is not None and args.train_data is not None:
        parser.error("Pass either --data or --train-data, not both.")
    if args.data is None and args.train_data is None:
        parser.error("One of --data or --train-data is required.")
    if args.development_data is not None and args.train_data is None:
        parser.error("--development-data requires the explicit --train-data form.")

    train_btr_net(
        data_csv=args.data,
        train_data_csv=args.train_data,
        development_data_csv=args.development_data,
        output_path=args.output,
        metrics_path=args.metrics_output,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        seed=args.seed,
        split_seed=args.split_seed,
        train_fraction=args.train_fraction,
        split_mode=args.split_mode,
        selection_metric=args.selection_metric,
        source_filter=args.source_filter,
        sampling_mode=args.sampling_mode,
        normalization_basis=args.normalization_basis,
        class_weight_basis=args.class_weight_basis,
        threshold_values=args.thresholds,
        threshold_selection_metric=args.threshold_selection_metric,
        device=args.device,
    )


if __name__ == "__main__":
    main()
