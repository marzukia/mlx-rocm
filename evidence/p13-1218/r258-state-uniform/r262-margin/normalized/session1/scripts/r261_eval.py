#!/usr/bin/env python3
"""R261 plateau, stall, trend, and ten-process margin evaluation."""

import importlib.util
import json
import os
import statistics
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "r258_eval_for_r261", Path(__file__).with_name("r258_eval.py")
)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

LINE_MS = 127.223153053
R259_LABELS = tuple(f"R259-BASE-{index}" for index in range(1, 6))
R261_LABELS = tuple(f"R261-{index}" for index in range(1, 6))


def _numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _steady_records(item):
    if not item:
        return []
    return [
        record
        for record in (item.get("r255_repetitions") or [])
        if not record.get("cold") and _numeric(record.get("wall_ms"))
    ]


def _valid(item, expected):
    if not item or item.get("status") != "COMPLETE" or item.get("rc") != 0:
        return False
    if (item.get("identity") or {}).get("status") != "MATCH" or item.get(
        "closure_gate_pass"
    ) is not True:
        return False
    if item.get("r257_load_witness_pass") is not True:
        return False
    records = _steady_records(item)
    if len(records) != expected:
        return False
    return all(
        record.get("hits") == 125
        and record.get("evictions") == 0
        and isinstance(record.get("resident_entries"), int)
        and record.get("resident_entries") > 0
        and isinstance(record.get("resident_bytes"), int)
        and record.get("resident_bytes") > 0
        for record in records
    )


def _trend(records):
    if len(records) < 4:
        return {"slope_ms_per_rep": None, "se": None, "t": None}
    xs = [
        record.get("rep") if isinstance(record.get("rep"), (int, float)) else index
        for index, record in enumerate(records)
    ]
    walls = [record["wall_ms"] for record in records]
    x_mean = statistics.mean(xs)
    y_mean = statistics.mean(walls)
    denominator = sum((x - x_mean) ** 2 for x in xs)
    if not denominator:
        return {"slope_ms_per_rep": None, "se": None, "t": None}
    slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, walls)) / denominator
    residual = sum(
        (y - (y_mean + slope * (x - x_mean))) ** 2 for x, y in zip(xs, walls)
    )
    se = (residual / (len(walls) - 2) / denominator) ** 0.5 if len(walls) > 2 else None
    if se:
        t = slope / se
    elif slope == 0:
        t = 0.0
    else:
        t = None
    return {"slope_ms_per_rep": slope, "se": se, "t": t}


def _process(item, expected):
    records = _steady_records(item)
    walls = [record["wall_ms"] for record in records]
    raw_median = statistics.median(walls) if walls else None
    threshold = 1.25 * raw_median if raw_median is not None else None
    kept = [
        record
        for record in records
        if threshold is not None and record["wall_ms"] <= threshold
    ]
    stalls = [
        record
        for record in records
        if threshold is not None and record["wall_ms"] > threshold
    ]
    plateau = (
        statistics.median([record["wall_ms"] for record in kept]) if kept else None
    )
    trend = _trend(kept)
    nonstall_walls = [record["wall_ms"] for record in kept]
    w15_values = nonstall_walls[-15:] if nonstall_walls else []
    w5_values = nonstall_walls[-5:] if nonstall_walls else []
    w15 = statistics.median(w15_values) if w15_values else None
    w5 = statistics.median(w5_values) if w5_values else None
    t = trend["t"]
    window_difference = abs(w15 - w5) if w15 is not None and w5 is not None else None
    settled = (
        t is not None
        and window_difference is not None
        and abs(t) < 3
        and window_difference <= 1.5
    )
    return {
        "valid": _valid(item, expected),
        "raw_median_ms": raw_median,
        "plateau_ms": plateau,
        "stall_threshold_ms": threshold,
        "stall_count": len(stalls),
        "stall_indices": [record.get("rep") for record in stalls],
        "nonstall_count": len(kept),
        "slope_ms_per_rep": trend["slope_ms_per_rep"],
        "slope_se": trend["se"],
        "t": t,
        "W15_ms": w15,
        "W5_ms": w5,
        "D15_ms": (
            trend["slope_ms_per_rep"] * 15
            if trend["slope_ms_per_rep"] is not None
            else None
        ),
        "window_difference_ms": window_difference,
        "settled": settled,
    }


def _stats(values):
    if not values:
        return {
            "n": 0,
            "mean_ms": None,
            "sd_ms": None,
            "sem_ms": None,
            "margin_ms": None,
            "margin_sem": None,
            "verdict": "UNEXECUTED_STATISTIC",
        }
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    sem = sd / (len(values) ** 0.5) if len(values) > 1 else None
    margin = mean - LINE_MS
    margin_sem = margin / sem if sem else None
    if sem is None:
        verdict = "UNEXECUTED_STATISTIC"
    elif margin < -3 * sem:
        verdict = "MET"
    elif margin > 3 * sem:
        verdict = "FAIL"
    else:
        verdict = "UNRESOLVED"
    return {
        "n": len(values),
        "mean_ms": mean,
        "sd_ms": sd,
        "sem_ms": sem,
        "margin_ms": margin,
        "margin_sem": margin_sem,
        "verdict": verdict,
    }


def _session(processes, labels):
    values = [processes[label]["plateau_ms"] for label in labels]
    result = _stats(values)
    result.update(
        {
            "labels": list(labels),
            "plateau_medians_ms": values,
            "stall_count": sum(processes[label]["stall_count"] for label in labels),
            "stall_indices": {
                label: processes[label]["stall_indices"] for label in labels
            },
            "spread_ms": max(values) - min(values) if values else None,
        }
    )
    return result


def _r259_processes():
    path = os.environ.get("R261_R259_ANALYSIS")
    if not path or not Path(path).exists():
        return {}, ["R259_ANALYSIS_MISSING"]
    stored = json.loads(Path(path).read_text())
    by_label = {item.get("label"): item for item in stored.get("phases", [])}
    processes = {label: _process(by_label.get(label), 9) for label in R259_LABELS}
    invalid = [label for label in R259_LABELS if not processes[label]["valid"]]
    return processes, invalid


def evaluate(phases, arm_specs):
    by_label = {item.get("label"): item for item in phases}
    labels = list(arm_specs)
    processes = {label: _process(by_label.get(label), 9) for label in labels}
    invalid = [label for label in labels if not processes[label]["valid"]]
    r259_processes, r259_invalid = _r259_processes()
    stop_reason = base._stop_reason(phases)
    if stop_reason or invalid or r259_invalid or len(processes) != 5:
        return {
            "status": "VOID_AS_EXECUTED",
            "stop_reason": stop_reason or "UNEXECUTED_STATISTIC",
            "invalid_arms": invalid + r259_invalid,
            "arm_values": processes,
            "reads": {
                "R261": {
                    "outcome": "UNEXECUTED_STATISTIC",
                    "invalid_arms": invalid + r259_invalid,
                }
            },
            "grade_publishes": False,
            "percentage_from_round": "NOT_PUBLISHED",
            "reference_licence": "REFERENCE_LICENCE_WITHHELD",
            "session_label": "R261",
        }
    r259_session = _session(r259_processes, R259_LABELS)
    r261_session = _session(processes, R261_LABELS)
    pooled_values = (
        r259_session["plateau_medians_ms"] + r261_session["plateau_medians_ms"]
    )
    pooled = _stats(pooled_values)
    pooled["labels"] = list(R259_LABELS + R261_LABELS)
    pooled["stall_count"] = r259_session["stall_count"] + r261_session["stall_count"]
    shift = abs(r259_session["spread_ms"] - r261_session["spread_ms"]) > 2
    newer = _stats(r261_session["plateau_medians_ms"])
    verdict = pooled["verdict"]
    read = {
        "pool": pooled,
        "r259_session": r259_session,
        "r261_session": r261_session,
        "session_shift": {
            "condition_met": shift,
            "label": "SESSION_SHIFT_PRESENT" if shift else "NONE",
            "r259_spread_ms": r259_session["spread_ms"],
            "r261_spread_ms": r261_session["spread_ms"],
            "verdict_session": "CLOUDY" if shift else "POOLED",
            "newer_session_verdict": newer["verdict"] if shift else None,
            "verdict_application": "CLOUDY" if shift else "ANALYZER",
        },
        "outcome": verdict,
        "pooled_verdict": pooled["verdict"],
        "line_ms": LINE_MS,
        "three_sem_rule": True,
        "grade_publishes": False,
    }
    result = {
        "status": "EVALUATED",
        "reads": {"R261": read},
        "arm_values": processes,
        "invalid_arms": invalid,
        "r259_invalid_arms": r259_invalid,
        "grade_publishes": False,
        "percentage_from_round": "NOT_PUBLISHED",
        "reference_licence": "REFERENCE_LICENCE_WITHHELD",
        "session_label": "R261",
    }
    if os.environ.get("R261_RECORD_CORRECTION") == "1":
        result["gate_corrections"] = {
            "session_shift_verdict": {
                "original": "ANALYZER_APPLIED",
                "correction": "CLOUDY_APPLIES_SESSION_SHIFT",
                "reason": "Cloudy 2026-12-23 deliverable condition",
            }
        }
    return result


def terminal_report(phases, evaluation, log, all_labels):
    by_label = {item.get("label"): item for item in phases}
    for label in all_labels:
        item = by_label.get(label)
        if item is None:
            log(f"R261-TERMINAL-ARM phase={label} status=NOT_RUN")
            continue
        values = evaluation.get("arm_values", {}).get(label, {})
        identity = (item.get("identity") or {}).get("status", "NOT_EVALUABLE")
        log(
            f"R261-TERMINAL-ARM phase={label} rc={item.get('rc', 'NOT_RUN')} status={item.get('status', 'NOT_RUN')} identity={identity} plateau_ms={values.get('plateau_ms')} raw_median_ms={values.get('raw_median_ms')} stall_count={values.get('stall_count')} stall_indices={values.get('stall_indices')} slope_ms_per_rep={values.get('slope_ms_per_rep')} slope_se={values.get('slope_se')} t={values.get('t')} W15_ms={values.get('W15_ms')} W5_ms={values.get('W5_ms')} settled={values.get('settled')}"
        )
        if item.get("r255_repetitions") is not None:
            log(
                f"R261-TERMINAL-REPETITIONS phase={label} records={json.dumps(item.get('r255_repetitions', []), sort_keys=True)}"
            )
        if item.get("whole_process_dcache_stats"):
            log(
                f"R261-WHOLE-PROCESS phase={label} line={item['whole_process_dcache_stats']}"
            )
    for name, read in evaluation.get("reads", {}).items():
        log(f"R261-READ {name} {json.dumps(read, sort_keys=True)}")
    log(f"R261-RECONCILIATION requested_processes=5 delivered_processes={len(phases)}")
    log("R261-PUBLICATION REFERENCE_LICENCE_WITHHELD")
