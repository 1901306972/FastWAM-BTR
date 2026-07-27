#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


FEATURE_COLUMNS = ("jump", "jerk", "dirconf", "gtrans", "ijerk")
OUTPUT_COLUMNS = (
    *FEATURE_COLUMNS,
    "harmful",
    "intentional",
    "source",
    "suite",
    "task",
    "trial",
    "bound_idx",
)
RELEASE_COUNTS = {
    "n_samples": 8545,
    "n_harmful": 1686,
    "n_intentional": 2534,
}


def _float(row: dict[str, Any], key: str) -> float:
    value = row.get(key)
    if value is None or str(value).strip() == "":
        raise KeyError(f"Missing required numeric column: {key}")
    return float(value)


def _str(row: dict[str, Any], key: str, default: str = "") -> str:
    value = row.get(key)
    return default if value is None else str(value)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _has_complete_column(rows: list[dict[str, Any]], name: str) -> bool:
    return all(str(row.get(name, "")).strip() != "" for row in rows)


def apply_v3d_label_repair(
    harmful: np.ndarray,
    intentional: np.ndarray,
    jump: np.ndarray,
    dirconf: np.ndarray,
    gtrans: np.ndarray,
    source: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Apply the four v3d rules from workshop_v0.pdf section 3.5.

    The function only repairs labels. It never samples, drops, or rebalances
    rows. This distinction matters: the paper's 8,545/1,686/2,534 counts are
    properties of the released input dataset, not targets to manufacture from
    a different boundary collection.
    """
    h_before = harmful.astype(np.float32, copy=True)
    i_before = intentional.astype(np.float32, copy=True)
    h = h_before.copy()
    i = i_before.copy()

    gripper_transition = gtrans > 0.3
    big_jump_aligned = (jump > 0.2) & (dirconf < 0.5)
    big_jump_large_conflict = (
        (jump > 0.5)
        & (dirconf >= 0.5)
        & (source == "stress_outcome")
    )
    mid_jump_conflict = (
        (jump >= 0.2)
        & (jump <= 0.5)
        & (dirconf >= 0.5)
        & (gtrans <= 0.3)
    )

    intentional_geometry = (
        gripper_transition | big_jump_aligned | big_jump_large_conflict
    )
    h[intentional_geometry] = 0.0
    i[intentional_geometry] = 1.0

    counts = {
        "gripper_transition": int(gripper_transition.sum()),
        "big_jump_aligned": int(big_jump_aligned.sum()),
        "big_jump_large_conflict_stress": int(big_jump_large_conflict.sum()),
        "mid_jump_conflict_kept_harmful": int(
            np.logical_and(mid_jump_conflict, h > 0.5).sum()
        ),
        "harmful_labels_cleared": int(
            np.logical_and(h_before > 0.5, h <= 0.5).sum()
        ),
        "intentional_labels_added": int(
            np.logical_and(i_before <= 0.5, i > 0.5).sum()
        ),
    }
    return h, i, counts


def load_boundary_rows(path: Path, method: str) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if method:
        rows = [
            row
            for row in rows
            if not str(row.get("method", "")).strip()
            or str(row.get("method")) == method
        ]
    if not rows:
        raise ValueError(f"No rows found in {path} for method={method!r}")
    return rows


def build_dataset(
    boundary_csv: Path,
    output_csv: Path,
    *,
    method: str = "none",
    summary_output: Path | None = None,
    verify_release_counts: bool = False,
) -> dict[str, Any]:
    rows = load_boundary_rows(boundary_csv, method=method)

    jump = np.asarray([_float(row, "jump") for row in rows], dtype=np.float32)
    jerk = np.asarray([_float(row, "jerk") for row in rows], dtype=np.float32)
    dirconf = np.asarray([_float(row, "dirconf") for row in rows], dtype=np.float32)
    gtrans = np.asarray(
        [
            _float(row, "gtrans")
            if str(row.get("gtrans", "")).strip()
            else _float(row, "gripper_jump")
            for row in rows
        ],
        dtype=np.float32,
    )
    ijerk = np.asarray([_float(row, "ijerk") for row in rows], dtype=np.float32)

    if _has_complete_column(rows, "harmful"):
        harmful = np.asarray([_float(row, "harmful") for row in rows], dtype=np.float32)
        harmful_origin = "input_column"
    else:
        harmful = np.asarray(
            [1.0 if int(_float(row, "ep_success")) == 0 else 0.0 for row in rows],
            dtype=np.float32,
        )
        harmful_origin = "failed_episode_outcome"

    if _has_complete_column(rows, "intentional"):
        intentional = np.asarray(
            [_float(row, "intentional") for row in rows], dtype=np.float32
        )
        intentional_origin = "input_column"
    else:
        intentional = np.zeros(len(rows), dtype=np.float32)
        intentional_origin = "zero_before_v3d_repair"

    source = np.asarray(
        [_str(row, "source", "stress_outcome") for row in rows], dtype=object
    )
    harmful, intentional, repair_counts = apply_v3d_label_repair(
        harmful=harmful,
        intentional=intentional,
        jump=jump,
        dirconf=dirconf,
        gtrans=gtrans,
        source=source,
    )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(OUTPUT_COLUMNS))
        writer.writeheader()
        for idx, row in enumerate(rows):
            writer.writerow(
                {
                    "jump": float(jump[idx]),
                    "jerk": float(jerk[idx]),
                    "dirconf": float(dirconf[idx]),
                    "gtrans": float(gtrans[idx]),
                    "ijerk": float(ijerk[idx]),
                    "harmful": float(harmful[idx]),
                    "intentional": float(intentional[idx]),
                    "source": str(source[idx]),
                    "suite": _str(row, "suite"),
                    "task": _str(row, "task"),
                    "trial": _str(row, "trial"),
                    "bound_idx": _str(row, "bound_idx"),
                }
            )

    summary: dict[str, Any] = {
        "input": str(boundary_csv),
        "input_sha256": _sha256(boundary_csv),
        "output": str(output_csv),
        "output_sha256": _sha256(output_csv),
        "method_filter": method,
        "n_samples": int(len(rows)),
        "n_harmful": int(harmful.sum()),
        "n_intentional": int(intentional.sum()),
        "harmful_origin": harmful_origin,
        "intentional_origin": intentional_origin,
        "source_counts": dict(sorted(Counter(str(value) for value in source).items())),
        "suite_counts": dict(
            sorted(Counter(_str(row, "suite") for row in rows).items())
        ),
        "label_repair_counts": repair_counts,
        "release_counts": dict(RELEASE_COUNTS),
        "matches_release_counts": all(
            int(RELEASE_COUNTS[key])
            == int(
                {
                    "n_samples": len(rows),
                    "n_harmful": harmful.sum(),
                    "n_intentional": intentional.sum(),
                }[key]
            )
            for key in RELEASE_COUNTS
        ),
    }

    if verify_release_counts and not summary["matches_release_counts"]:
        raise ValueError(
            "The repaired dataset does not match the released v3d counts. "
            "This means the input is not the paper's released enriched dataset; "
            "do not subsample it to manufacture matching counts. "
            f"Observed n/harmful/intentional="
            f"{summary['n_samples']}/{summary['n_harmful']}/{summary['n_intentional']}."
        )

    if summary_output is not None:
        summary_output.parent.mkdir(parents=True, exist_ok=True)
        summary_output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply the workshop_v0.pdf v3d label-repair rules without resampling."
    )
    parser.add_argument("--boundary-csv", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--summary-output", type=Path, default=None)
    parser.add_argument("--method", default="none")
    parser.add_argument(
        "--verify-release-counts",
        action="store_true",
        help=(
            "Fail unless the input plus label repair naturally reproduces the "
            "paper's 8545/1686/2534 counts. Never changes the row set."
        ),
    )
    args = parser.parse_args()

    summary = build_dataset(
        boundary_csv=args.boundary_csv,
        output_csv=args.output,
        method=args.method,
        summary_output=args.summary_output,
        verify_release_counts=args.verify_release_counts,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
