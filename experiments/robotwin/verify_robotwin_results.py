"""Verify that a RoboTwin full-evaluation directory is complete and consistent."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TASK_FILE = PROJECT_ROOT / "third_party" / "RoboTwin" / "task_config" / "_eval_step_limit.yml"
PHASES = ("clean", "random")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--task-file", type=Path, default=DEFAULT_TASK_FILE)
    return parser.parse_args()


def parse_rate(path: Path) -> float:
    last_value: float | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            last_value = float(line.strip())
        except ValueError:
            continue
    if last_value is None:
        raise ValueError("no numeric success rate found")
    return last_value


def valid_rate(value: object, *, context: str, errors: list[str]) -> float | None:
    try:
        rate = float(value)
    except (TypeError, ValueError):
        errors.append(f"{context}: missing or non-numeric rate {value!r}")
        return None
    if not 0.0 <= rate <= 1.0:
        errors.append(f"{context}: rate outside [0, 1]: {rate}")
    return rate


def main() -> int:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    errors: list[str] = []

    if not run_dir.is_dir():
        print(f"FAIL: run directory not found: {run_dir}")
        return 1
    if not args.task_file.is_file():
        print(f"FAIL: task file not found: {args.task_file}")
        return 1

    with args.task_file.open("r", encoding="utf-8") as f:
        task_map = yaml.safe_load(f)
    if not isinstance(task_map, dict) or not task_map:
        print(f"FAIL: invalid task file: {args.task_file}")
        return 1
    expected_tasks = list(task_map)
    expected_set = set(expected_tasks)

    failed_path = run_dir / "failed_tasks.txt"
    if failed_path.exists() and failed_path.read_text(encoding="utf-8").strip():
        errors.append(f"failed tasks recorded in {failed_path}")

    csv_path = run_dir / "summary.csv"
    json_path = run_dir / "summary.json"
    csv_rates: dict[str, dict[str, float]] = {}
    if not csv_path.is_file():
        errors.append(f"missing summary CSV: {csv_path}")
    else:
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        rows_by_task = {row.get("task_name", ""): row for row in rows}
        unexpected = set(rows_by_task) - expected_set - {"__overall__"}
        missing = expected_set - set(rows_by_task)
        if unexpected:
            errors.append(f"unexpected CSV tasks: {sorted(unexpected)}")
        if missing:
            errors.append(f"missing CSV tasks: {sorted(missing)}")
        if "__overall__" not in rows_by_task:
            errors.append("missing CSV overall row")
        for task in expected_tasks:
            row = rows_by_task.get(task)
            if row is None:
                continue
            rates: dict[str, float] = {}
            for phase in PHASES:
                rate = valid_rate(row.get(f"{phase}_success_rate"), context=f"CSV {task}/{phase}", errors=errors)
                if rate is not None:
                    rates[phase] = rate
            if len(rates) == len(PHASES):
                csv_rates[task] = rates

    if not json_path.is_file():
        errors.append(f"missing summary JSON: {json_path}")
    else:
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            records = payload["per_task"]
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            errors.append(f"invalid summary JSON: {exc!r}")
            records = []
        json_rates = {record.get("task_name"): record for record in records if isinstance(record, dict)}
        if set(json_rates) != expected_set:
            errors.append("JSON per_task names do not exactly match the official task list")
        for task, csv_values in csv_rates.items():
            record = json_rates.get(task, {})
            for phase, csv_rate in csv_values.items():
                json_rate = valid_rate(record.get(f"{phase}_success_rate"), context=f"JSON {task}/{phase}", errors=errors)
                if json_rate is not None and abs(json_rate - csv_rate) > 1e-12:
                    errors.append(f"CSV/JSON mismatch for {task}/{phase}: {csv_rate} != {json_rate}")

    for task, rates in csv_rates.items():
        for phase in PHASES:
            result_path = run_dir / task / f"_result_{phase}.txt"
            if not result_path.is_file():
                errors.append(f"missing result file: {result_path}")
                continue
            try:
                raw_rate = parse_rate(result_path)
            except (OSError, ValueError) as exc:
                errors.append(f"invalid result file {result_path}: {exc}")
                continue
            if abs(raw_rate - rates[phase]) > 1e-12:
                errors.append(f"summary/result mismatch for {task}/{phase}: {rates[phase]} != {raw_rate}")

    if errors:
        print("FAIL")
        for error in errors:
            print(f"- {error}")
        return 1

    print(f"PASS: {len(expected_tasks)} tasks, both phases, no failed tasks: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
