#!/usr/bin/env python3
"""R263v3 per-process metrics; the bank-time combiner applies the ordered reads."""

import importlib.util
import json
import os
import statistics
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "r258_eval_for_r263v3", Path(__file__).with_name("r258_eval.py")
)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)


def _mean(values):
    return statistics.mean(values) if values else None


def _se(values):
    return statistics.stdev(values) / (len(values) ** 0.5) if len(values) > 1 else 0.0


def _ols(pairs):
    if len(pairs) < 4:
        return {"slope_ms_per_rep": None, "se": None, "t": None}
    xs = [item[0] for item in pairs]
    ys = [item[1] for item in pairs]
    x_mean = statistics.mean(xs)
    y_mean = statistics.mean(ys)
    denominator = sum((x - x_mean) ** 2 for x in xs)
    slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denominator
    residual = sum((y - (y_mean + slope * (x - x_mean))) ** 2 for x, y in zip(xs, ys))
    se = (
        (residual / (len(pairs) - 2) / denominator) ** 0.5
        if len(pairs) > 2 and denominator
        else None
    )
    return {"slope_ms_per_rep": slope, "se": se, "t": slope / se if se else None}


def _metrics(item):
    records = (item or {}).get("r255_repetitions") or []
    walls = [
        record["wall_ms"]
        for record in records
        if not record.get("cold") and isinstance(record.get("wall_ms"), (int, float))
    ]
    raw_median = statistics.median(walls) if walls else None
    cutoff = 1.5 * raw_median if raw_median is not None else None
    stalls = [
        index
        for index, wall in enumerate(walls)
        if cutoff is not None and wall > cutoff
    ]
    plateau_pairs = [
        (index, wall)
        for index, wall in enumerate(walls)
        if 19 <= index < 60 and (cutoff is None or wall <= cutoff)
    ]
    early_pairs = [
        (index, wall)
        for index, wall in enumerate(walls)
        if 2 <= index < 12 and (cutoff is None or wall <= cutoff)
    ]
    plateau_walls = [wall for _, wall in plateau_pairs]
    early_walls = [wall for _, wall in early_pairs]
    plateau_mean = _mean(plateau_walls)
    early_mean = _mean(early_walls)
    plateau_se = _se(plateau_walls)
    early_se = _se(early_walls)
    delta = (
        early_mean - plateau_mean
        if early_mean is not None and plateau_mean is not None
        else None
    )
    delta_se = (
        (early_se**2 + plateau_se**2) ** 0.5
        if early_se is not None and plateau_se is not None
        else None
    )
    release_counts = []
    release_evidence = []
    for record in records:
        phase = record.get("phase_ms") or {}
        count = record.get("release_call_count", phase.get("release_call_count"))
        evidence = record.get(
            "cache_release_evidence", phase.get("cache_release_evidence", [])
        )
        if count is not None:
            release_counts.append(count)
        release_evidence.extend(evidence or [])
    result = {
        "walls_ms": walls,
        "steady_repetitions": len(walls),
        "raw_median_ms": raw_median,
        "stall_cutoff_ms": cutoff,
        "stall_count": len(stalls),
        "stall_indices": stalls,
        "plateau_repetitions": len(plateau_walls),
        "plateau_mean_ms": plateau_mean,
        "plateau_median_ms": (
            statistics.median(plateau_walls) if plateau_walls else None
        ),
        "plateau_se_ms": plateau_se,
        "plateau_first3_ms": plateau_walls[:3],
        "plateau_last3_ms": plateau_walls[-3:],
        "early_repetitions": len(early_walls),
        "early_mean_ms": early_mean,
        "early_se_ms": early_se,
        "early_minus_plateau_delta_ms": delta,
        "early_minus_plateau_delta_se_ms": delta_se,
        "release_call_counts": release_counts,
        "cache_release_evidence": release_evidence,
    }
    result.update(_ols(plateau_pairs))
    return result


def evaluate(phases, arm_specs):
    by_label = {item["label"]: item for item in phases}
    classes = {label: base._class(by_label.get(label)) for label in arm_specs}
    invalid = [label for label in arm_specs if classes[label] == "invalid"]
    missing = [label for label in arm_specs if classes[label] == "missing"]
    null_arms = [label for label in arm_specs if classes[label] == "null"]
    arm_values = {label: _metrics(by_label.get(label)) for label in arm_specs}
    stop_reason = base._stop_reason(phases)
    if stop_reason or any(classes[label] != "valid" for label in arm_specs):
        return {
            "status": "VOID_AS_EXECUTED",
            "stop_reason": stop_reason or "INVALID_ARMS",
            "invalid_arms": invalid,
            "missing_arms": missing,
            "null_arms": null_arms,
            "arm_values": arm_values,
            "reads": {},
            "grade_publishes": False,
            "reference_licence": "REFERENCE_LICENCE_WITHHELD",
            "frozen_anchor_context": "79.690850 per cent",
        }
    return {
        "status": "EVALUATED",
        "session_label": os.environ.get("R258_SESSION_LABEL", "R263V3"),
        "arm_values": arm_values,
        "reads": {
            "session_metrics": {"arms": arm_values, "verdict_application": "CLOUDY"}
        },
        "invalid_arms": [],
        "missing_arms": [],
        "null_arms": [],
        "grade_publishes": False,
        "percentage_from_round": "NOT_PUBLISHED",
        "reference_licence": "REFERENCE_LICENCE_WITHHELD",
        "frozen_anchor_context": "79.690850 per cent",
    }


def terminal_report(phases, evaluation, log, all_labels):
    by_label = {item["label"]: item for item in phases}
    for label in all_labels:
        item = by_label.get(label)
        if item is None:
            log(f"R263V3-TERMINAL-ARM phase={label} status=NOT_RUN")
            continue
        values = evaluation.get("arm_values", {}).get(label, {})
        identity = (item.get("identity") or {}).get("status", "NOT_EVALUABLE")
        log(
            f"R263V3-TERMINAL-ARM phase={label} rc={item.get('rc', 'NOT_RUN')} status={item.get('status', 'NOT_RUN')} identity={identity} metrics={json.dumps(values, sort_keys=True)}"
        )
        for release in values.get("cache_release_evidence", []):
            log(
                f"R263V3-CACHE-RELEASE phase={label} evidence={json.dumps(release, sort_keys=True)}"
            )
    for name, read in evaluation.get("reads", {}).items():
        log(f"R263V3-READ {name} {json.dumps(read, sort_keys=True)}")
    log(
        "R263V3-PUBLICATION REFERENCE_LICENCE_WITHHELD FROZEN_ANCHOR_CONTEXT=79.690850 per cent VERDICT_APPLICATION=CLOUDY"
    )
