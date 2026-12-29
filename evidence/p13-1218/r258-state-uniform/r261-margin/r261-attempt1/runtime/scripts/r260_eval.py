#!/usr/bin/env python3
"""R260 settling evaluation and terminal output."""

import importlib.util
import json
import statistics
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "r258_eval_for_r260", Path(__file__).with_name("r258_eval.py")
)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)


def _ols(walls):
    if len(walls) < 4:
        return {"slope_ms_per_rep": None, "se": None}
    xs = list(range(len(walls)))
    x_mean = statistics.mean(xs)
    y_mean = statistics.mean(walls)
    denominator = sum((x - x_mean) ** 2 for x in xs)
    slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, walls)) / denominator
    residual = sum(
        (y - (y_mean + slope * (x - x_mean))) ** 2 for x, y in zip(xs, walls)
    )
    se = (
        (residual / (len(walls) - 2) / denominator) ** 0.5
        if len(walls) > 2 and denominator
        else None
    )
    return {"slope_ms_per_rep": slope, "se": se}


def _tail(item):
    walls = base._values((item or {}).get("label"), item)["walls_ms"]
    if len(walls) < 15:
        return {
            "walls_ms": walls,
            "last15_median_ms": None,
            "last5_median_ms": None,
            "last15_slope_ms_per_rep": None,
            "last15_slope_se": None,
            "settled": False,
            "median_difference_ms": None,
        }
    last15 = walls[-15:]
    last5 = walls[-5:]
    slope = _ols(last15)
    last15_median = statistics.median(last15)
    last5_median = statistics.median(last5)
    difference = abs(last15_median - last5_median)
    settled = abs(slope["slope_ms_per_rep"]) * 15 <= 1.5 and difference <= 1.5
    return {
        "walls_ms": walls,
        "last15_median_ms": last15_median,
        "last5_median_ms": last5_median,
        "last15_slope_ms_per_rep": slope["slope_ms_per_rep"],
        "last15_slope_se": slope["se"],
        "last15_vs_last5_difference_ms": difference,
        "settled": settled,
        "end_slope_abs_ms_per_rep": abs(slope["slope_ms_per_rep"]),
        "peak_wall_ms": max(walls),
    }


def evaluate(phases, arm_specs):
    by_label = {item["label"]: item for item in phases}
    classes = {label: base._class(by_label.get(label)) for label in arm_specs}
    invalid = [label for label in arm_specs if classes[label] == "invalid"]
    missing = [label for label in arm_specs if classes[label] == "missing"]
    null_arms = [label for label in arm_specs if classes[label] == "null"]
    arm_values = {}
    for label in arm_specs:
        item = by_label.get(label)
        values = base._values(label, item)
        values.update(_tail(item))
        arm_values[label] = values
    stop_reason = base._stop_reason(phases)
    if stop_reason or not any(classes[label] == "valid" for label in arm_specs):
        return {
            "status": "VOID_AS_EXECUTED",
            "stop_reason": stop_reason or "NO_VALID_ARMS",
            "invalid_arms": invalid,
            "missing_arms": missing,
            "null_arms": null_arms,
            "arm_values": arm_values,
            "reads": {},
            "reference_licence": "REFERENCE_LICENCE_WITHHELD",
            "frozen_anchor_context": "79.690850 per cent",
        }
    valid = [label for label in arm_specs if classes[label] == "valid"]
    tails = {label: arm_values[label] for label in valid}
    both_settled = len(valid) == len(arm_specs) and all(
        tails[label]["settled"] for label in valid
    )
    medians = [tails[label]["last15_median_ms"] for label in valid]
    median_difference = abs(medians[0] - medians[1]) if len(medians) == 2 else None
    read_a = both_settled and median_difference is not None and median_difference <= 1.5
    read_b = any(
        not tails[label]["settled"] and tails[label]["end_slope_abs_ms_per_rep"] >= 0.1
        for label in valid
    )
    read_c = any(
        tails[label]["last15_median_ms"] is not None
        and tails[label]["last15_median_ms"] > 200
        for label in valid
    )
    if read_c:
        outcome = "MEMORY_GROWTH_TRANSIENT"
    elif read_b:
        outcome = "SETTLING_RULE_REQUIRED"
    elif read_a:
        outcome = "STATE_UNIFORM_LEVEL"
    else:
        outcome = "UNRESOLVED"
    protocol_answer = None
    if read_a:
        level = statistics.median(medians)
        protocol_answer = {
            "level_ms": level,
            "distance_from_line_ms": level - 127.223153053,
            "adoption": "NOT_ADOPTED",
        }
    counter_evidence = {}
    for label in valid:
        item = by_label[label]
        records = item.get("r255_repetitions") or []
        counter_evidence[label] = {
            "last_record": records[-1] if records else None,
            "whole_process_dcache_stats": item.get("whole_process_dcache_stats"),
        }
    reads = {
        "convergence": {
            "arm_values": tails,
            "both_settled": both_settled,
            "last15_median_difference_ms": median_difference,
            "read_a": {
                "condition_met": read_a,
                "outcome": "STATE_UNIFORM_LEVEL" if read_a else "NOT_MET",
            },
            "read_b": {
                "condition_met": read_b,
                "outcome": (
                    "REPETITION_COUNT_CANNOT_DEFINE_GRADED_ARM" if read_b else "NOT_MET"
                ),
                "settling_rule_required": read_b,
            },
            "read_c": {
                "condition_met": read_c,
                "outcome": "MEMORY_GROWTH_TRANSIENT" if read_c else "NOT_MET",
                "counter_evidence": counter_evidence,
            },
            "protocol_answer": protocol_answer,
            "outcome": outcome,
        }
    }
    return {
        "status": "EVALUATED",
        "reads": reads,
        "arm_values": arm_values,
        "invalid_arms": invalid,
        "missing_arms": missing,
        "null_arms": null_arms,
        "void_arms": invalid + missing,
        "grade_publishes": False,
        "percentage_from_round": "NOT_PUBLISHED",
        "reference_licence": "REFERENCE_LICENCE_WITHHELD",
        "frozen_anchor_context": "79.690850 per cent",
        "session_label": "R260",
    }


def terminal_report(phases, evaluation, log, all_labels):
    by_label = {item["label"]: item for item in phases}
    for label in all_labels:
        item = by_label.get(label)
        if item is None:
            log(f"R260-TERMINAL-ARM phase={label} status=NOT_RUN")
            continue
        values = evaluation.get("arm_values", {}).get(label, {})
        identity = (item.get("identity") or {}).get("status", "NOT_EVALUABLE")
        log(
            f"R260-TERMINAL-ARM phase={label} rc={item.get('rc', 'NOT_RUN')} status={item.get('status', 'NOT_RUN')} identity={identity} last15_median_ms={values.get('last15_median_ms')} last5_median_ms={values.get('last5_median_ms')} last15_slope_ms_per_rep={values.get('last15_slope_ms_per_rep')} last15_slope_se={values.get('last15_slope_se')} settled={values.get('settled')}"
        )
        if item.get("r255_repetitions") is not None:
            log(
                f"R260-TERMINAL-REPETITIONS phase={label} records={json.dumps(item.get('r255_repetitions', []), sort_keys=True)}"
            )
            for record in item.get("r255_repetitions", []):
                if record.get("cold"):
                    log(
                        f"R260-COLD-CLOSURE phase={label} rep={record.get('rep')} closure_residual_ms={record.get('closure_residual_ms')}"
                    )
        if item.get("whole_process_dcache_stats"):
            log(
                f"R260-WHOLE-PROCESS phase={label} line={item['whole_process_dcache_stats']}"
            )
    for name, read in evaluation.get("reads", {}).items():
        log(f"R260-READ {name} {json.dumps(read, sort_keys=True)}")
    log(
        "R260-PUBLICATION REFERENCE_LICENCE_WITHHELD FROZEN_ANCHOR_CONTEXT=79.690850 per cent"
    )
