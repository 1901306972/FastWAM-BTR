#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PROTOCOL = Path(__file__).with_name("evaluation_protocol.json")


def _resolve(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _exact_mcnemar(destroyed: int, rescued: int) -> float:
    discordant = destroyed + rescued
    if discordant == 0:
        return 1.0
    lower = min(destroyed, rescued)
    tail = sum(math.comb(discordant, index) for index in range(lower + 1)) / (2**discordant)
    return float(min(1.0, 2.0 * tail))


def _pair_task(
    task: str, baseline_path: Path, btr_path: Path, boundary_path: Path
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    baseline_rows = _read(baseline_path)
    btr_rows = _read(btr_path)
    if len(baseline_rows) != 20 or len(btr_rows) != 20:
        raise ValueError(f"Expected 20 paired trials for {task}")
    baseline = {int(row["trial"]): row for row in baseline_rows}
    btr = {int(row["trial"]): row for row in btr_rows}
    if set(baseline) != set(btr):
        raise ValueError(f"Trial IDs do not match for {task}")

    pairs: list[dict[str, Any]] = []
    for trial in sorted(baseline):
        left = baseline[trial]
        right = btr[trial]
        identity_fields = (
            "accepted_env_seed",
            "instruction_sha256",
            "canonical_initial_observation_sha256",
        )
        mismatch = [field for field in identity_fields if left[field] != right[field]]
        if mismatch:
            raise ValueError(f"Pairing mismatch task={task} trial={trial}: {mismatch}")
        baseline_success = int(left["success"])
        btr_success = int(right["success"])
        pairs.append(
            {
                "task": task,
                "trial": trial,
                "accepted_env_seed": int(left["accepted_env_seed"]),
                "baseline_success": baseline_success,
                "btr_success": btr_success,
                "pair_class": (
                    "baseline_success_btr_success"
                    if baseline_success and btr_success
                    else "baseline_success_btr_failure"
                    if baseline_success
                    else "baseline_failure_btr_success"
                    if btr_success
                    else "baseline_failure_btr_failure"
                ),
            }
        )

    counts = {name: 0 for name in (
        "baseline_success_btr_success",
        "baseline_success_btr_failure",
        "baseline_failure_btr_success",
        "baseline_failure_btr_failure",
    )}
    for pair in pairs:
        counts[pair["pair_class"]] += 1
    boundary_rows = _read(boundary_path)
    repairs = sum(int(row["repaired"]) for row in boundary_rows)
    repaired_trials = len({int(row["trial"]) for row in boundary_rows if int(row["repaired"])})
    summary = {
        "task": task,
        "n": len(pairs),
        "baseline_success": sum(pair["baseline_success"] for pair in pairs),
        "btr_success": sum(pair["btr_success"] for pair in pairs),
        "delta": sum(pair["btr_success"] - pair["baseline_success"] for pair in pairs),
        **counts,
        "exact_mcnemar_pvalue": _exact_mcnemar(
            counts["baseline_success_btr_failure"],
            counts["baseline_failure_btr_success"],
        ),
        "repair_boundaries": repairs,
        "trials_with_repair": repaired_trials,
    }
    return summary, pairs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument(
        "--btr-root",
        type=Path,
        default=None,
        help="Optional completed retry root to analyze.",
    )
    args = parser.parse_args()
    protocol = json.loads(args.protocol.resolve().read_text(encoding="utf-8"))
    tasks = list(protocol["partition"]["held_out_test_tasks"])
    baseline_root = _resolve(protocol["artifacts"]["held_out_baseline_root"])
    btr_root = (
        args.btr_root.expanduser().resolve()
        if args.btr_root is not None
        else _resolve(protocol["artifacts"]["evaluation_root"])
    )
    output_root = btr_root / "analysis"
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"Refusing to overwrite analysis: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)

    per_task = []
    all_pairs = []
    for task in tasks:
        summary, pairs = _pair_task(
            task,
            baseline_root / task / "per_trial.csv",
            btr_root / task / "per_trial.csv",
            btr_root / task / "per_boundary.csv",
        )
        per_task.append(summary)
        all_pairs.extend(pairs)

    overall_counts = {
        name: sum(int(row[name]) for row in per_task)
        for name in (
            "baseline_success_btr_success",
            "baseline_success_btr_failure",
            "baseline_failure_btr_success",
            "baseline_failure_btr_failure",
        )
    }
    overall = {
        "n": len(all_pairs),
        "baseline_success": sum(pair["baseline_success"] for pair in all_pairs),
        "btr_success": sum(pair["btr_success"] for pair in all_pairs),
        "delta": sum(pair["btr_success"] - pair["baseline_success"] for pair in all_pairs),
        **overall_counts,
        "exact_mcnemar_pvalue": _exact_mcnemar(
            overall_counts["baseline_success_btr_failure"],
            overall_counts["baseline_failure_btr_success"],
        ),
        "repair_boundaries": sum(int(row["repair_boundaries"]) for row in per_task),
        "trials_with_repair": sum(int(row["trials_with_repair"]) for row in per_task),
    }
    payload = {
        "schema_version": 1,
        "valid": True,
        "strict_pairing_verified": True,
        "per_task": per_task,
        "overall": overall,
    }
    (output_root / "analysis_summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with (output_root / "analysis_summary.csv").open("x", newline="", encoding="utf-8") as stream:
        fields = list(per_task[0])
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(per_task)
    with (output_root / "paired_trials.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_pairs[0]))
        writer.writeheader()
        writer.writerows(all_pairs)

    report = [
        "# RoboTwin Domain-Trained BTR Held-Out Result",
        "",
        "| Task | Baseline | BTR | Delta | Destroyed | Rescued | McNemar p |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in per_task:
        report.append(
            f"| {row['task']} | {row['baseline_success']}/{row['n']} | "
            f"{row['btr_success']}/{row['n']} | {row['delta']:+d} | "
            f"{row['baseline_success_btr_failure']} | "
            f"{row['baseline_failure_btr_success']} | "
            f"{row['exact_mcnemar_pvalue']:.6g} |"
        )
    report.extend(
        [
            "",
            f"Overall: baseline {overall['baseline_success']}/{overall['n']}, "
            f"BTR {overall['btr_success']}/{overall['n']}, delta {overall['delta']:+d}.",
            f"Paired flips: destroyed {overall['baseline_success_btr_failure']}, "
            f"rescued {overall['baseline_failure_btr_success']}; exact McNemar "
            f"p={overall['exact_mcnemar_pvalue']:.6g}.",
        ]
    )
    (output_root / "REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
