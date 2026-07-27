"""Geometry-only paired evaluation statistics and audits."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Mapping, Sequence


PAIR_FIELDS = (
    "seed",
    "env_seed",
    "renderer_offscreen_samples",
    "initial_state_hash",
    "initial_obs_hash",
    "plan0_raw_obs_hash",
    "plan0_model_obs_hash",
    "plan0_policy_image_hash",
    "plan0_policy_proprio_hash",
    "plan0_model_input_hash",
    "plan0_raw_chunk_hash",
    "replan",
    "obs_jitter",
)


def _trial_key(row: Mapping[str, str]) -> tuple[str, int, int]:
    return str(row["suite"]), int(row["task"]), int(row["trial"])


def _boundary_key(row: Mapping[str, str]) -> tuple[str, int, int, int]:
    return (*_trial_key(row), int(row["bound_idx"]))


def _binary(row: Mapping[str, str], field: str) -> int:
    value = int(float(row[field]))
    if value not in (0, 1):
        raise ValueError(f"{field} is not binary: {row[field]!r}")
    return value


def exact_mcnemar_pvalue(destroyed: int, rescued: int) -> float:
    discordant = int(destroyed) + int(rescued)
    if discordant == 0:
        return 1.0
    tail = sum(
        math.comb(discordant, index)
        for index in range(min(int(destroyed), int(rescued)) + 1)
    ) / (2**discordant)
    return min(1.0, 2.0 * tail)


def paired_outcomes(
    rows: Sequence[Mapping[str, str]], control: str, treatment: str
) -> dict[str, Any]:
    by_key: dict[tuple[str, int, int], dict[str, int]] = defaultdict(dict)
    for row in rows:
        if row["method"] in {control, treatment}:
            by_key[_trial_key(row)][str(row["method"])] = _binary(row, "success")
    if not by_key or any(set(value) != {control, treatment} for value in by_key.values()):
        raise ValueError(f"Incomplete paired outcomes for {control} vs {treatment}")
    counts = {
        "control_success_treatment_success": 0,
        "control_success_treatment_failure": 0,
        "control_failure_treatment_success": 0,
        "control_failure_treatment_failure": 0,
    }
    destroyed_keys: list[list[Any]] = []
    rescued_keys: list[list[Any]] = []
    for key, outcomes in sorted(by_key.items()):
        left, right = outcomes[control], outcomes[treatment]
        if left and right:
            counts["control_success_treatment_success"] += 1
        elif left and not right:
            counts["control_success_treatment_failure"] += 1
            destroyed_keys.append(list(key))
        elif not left and right:
            counts["control_failure_treatment_success"] += 1
            rescued_keys.append(list(key))
        else:
            counts["control_failure_treatment_failure"] += 1
    destroyed = counts["control_success_treatment_failure"]
    rescued = counts["control_failure_treatment_success"]
    return {
        "control": control,
        "treatment": treatment,
        "pairs": len(by_key),
        **counts,
        "destroyed": destroyed,
        "rescued": rescued,
        "net_gain": rescued - destroyed,
        "exact_mcnemar_pvalue": exact_mcnemar_pvalue(destroyed, rescued),
        "destroyed_trials": destroyed_keys,
        "rescued_trials": rescued_keys,
    }


def _group_success(rows: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for method in sorted({str(row["method"]) for row in rows}):
        selected = [row for row in rows if row["method"] == method]
        successes = sum(_binary(row, "success") for row in selected)
        output[method] = {
            "successes": successes,
            "episodes": len(selected),
            "success_rate": successes / len(selected),
        }
    return output


def _stratified_success(rows: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    suites: dict[str, Any] = {}
    tasks: dict[str, Any] = {}
    for suite in sorted({str(row["suite"]) for row in rows}):
        suites[suite] = _group_success([row for row in rows if row["suite"] == suite])
    for suite, task in sorted({(str(row["suite"]), int(row["task"])) for row in rows}):
        tasks[f"{suite}:{task}"] = _group_success(
            [
                row
                for row in rows
                if row["suite"] == suite and int(row["task"]) == task
            ]
        )
    return {"overall": _group_success(rows), "per_suite": suites, "per_task": tasks}


def audit_pairing(
    trial_rows: Sequence[Mapping[str, str]], methods: Sequence[str]
) -> dict[str, Any]:
    grouped: dict[tuple[str, int, int], dict[str, Mapping[str, str]]] = defaultdict(dict)
    for row in trial_rows:
        grouped[_trial_key(row)][str(row["method"])] = row
    expected = set(methods)
    errors: list[str] = []
    for key, by_method in sorted(grouped.items()):
        if set(by_method) != expected:
            errors.append(f"{key}: methods={sorted(by_method)} expected={sorted(expected)}")
            continue
        for field in PAIR_FIELDS:
            values = {str(row[field]) for row in by_method.values()}
            if len(values) != 1:
                errors.append(f"{key}: unpaired {field}={sorted(values)}")
    if errors:
        raise ValueError("Pairing audit failed:\n" + "\n".join(errors[:20]))
    return {
        "valid": True,
        "paired_trial_keys": len(grouped),
        "methods": list(methods),
        "equal_fields": list(PAIR_FIELDS),
    }


def audit_first_divergence(
    boundary_rows: Sequence[Mapping[str, str]], *, geometry_threshold: float
) -> dict[str, Any]:
    by_method_key: dict[str, dict[tuple[str, int, int, int], Mapping[str, str]]] = defaultdict(dict)
    by_trial_method: dict[tuple[str, int, int, str], list[Mapping[str, str]]] = defaultdict(list)
    for row in boundary_rows:
        by_method_key[str(row["method"])][_boundary_key(row)] = row
        by_trial_method[(*_trial_key(row), str(row["method"]))].append(row)

    errors: list[str] = []
    first_repairs = 0
    verified = 0
    for trial_method, rows in sorted(by_trial_method.items()):
        if trial_method[-1] != "btr":
            continue
        ordered = sorted(rows, key=lambda row: int(row["bound_idx"]))
        first_repair = next(
            (int(row["bound_idx"]) for row in ordered if _binary(row, "repaired")),
            None,
        )
        suite, task, trial, _ = trial_method
        limit = len(ordered) - 1 if first_repair is None else first_repair
        for row in ordered:
            index = int(row["bound_idx"])
            if index > limit:
                break
            baseline = by_method_key["none"].get((suite, task, trial, index))
            if baseline is None:
                errors.append(f"{(suite, task, trial, index)}: missing baseline boundary")
                continue
            for field in (
                "model_obs_hash",
                "prev_action_hash",
                "raw_chunk_hash",
                "action_prefix_hash",
            ):
                if row[field] != baseline[field]:
                    errors.append(
                        f"{(suite, task, trial, index)}: predivergence {field} mismatch"
                    )
            verified += 1
        if first_repair is not None:
            first_repairs += 1
            row = next(row for row in ordered if int(row["bound_idx"]) == first_repair)
            if float(row["gate"]) <= float(geometry_threshold):
                errors.append(f"{trial_method}: repair gate did not exceed threshold")
            if float(row["gtrans"]) > 0.3:
                errors.append(f"{trial_method}: repair violated gripper safety")
            if _binary(row, "preserved_by_gripper_safety"):
                errors.append(f"{trial_method}: repair also marked safety-preserved")
            if row["raw_chunk_hash"] == row["adapted_chunk_hash"]:
                errors.append(f"{trial_method}: repair did not change chunk")
    for row in boundary_rows:
        if row["method"] == "none" and row["raw_chunk_hash"] != row["adapted_chunk_hash"]:
            errors.append(f"{_boundary_key(row)}: baseline changed raw chunk")
    if errors:
        raise ValueError("First-divergence audit failed:\n" + "\n".join(errors[:20]))
    return {
        "valid": True,
        "first_repairs_audited": first_repairs,
        "predivergence_boundaries_verified": verified,
    }


def _boundary_summary(rows: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for method in sorted({str(row["method"]) for row in rows}):
        selected = [row for row in rows if row["method"] == method]
        repairs = sum(_binary(row, "repaired") for row in selected)
        preserved = sum(_binary(row, "preserved_by_gripper_safety") for row in selected)
        gates = [float(row["gate"]) for row in selected if row["gate"] != ""]
        output[method] = {
            "boundaries": len(selected),
            "repairs": repairs,
            "repair_rate": repairs / len(selected),
            "gripper_safety_preserves": preserved,
            "gate_mean": None if not gates else sum(gates) / len(gates),
            "gate_max": None if not gates else max(gates),
        }
    return output
