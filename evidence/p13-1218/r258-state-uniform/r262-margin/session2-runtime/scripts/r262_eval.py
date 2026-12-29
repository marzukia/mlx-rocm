#!/usr/bin/env python3
"""R262 two-session decision round and 25-process margin evaluation."""

import importlib.util
import json
import os
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "r261_eval_for_r262", Path(__file__).with_name("r261_eval.py")
)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

S1_LABELS = tuple(f"R262-S1-{index}" for index in range(1, 9))
S2_LABELS = tuple(f"R262-S2-{index}" for index in range(1, 8))
R259_LABELS = base.R259_LABELS
R261_LABELS = base.R261_LABELS


def _load(path, labels):
    if not path or not Path(path).exists():
        return {}, ["ANALYSIS_MISSING"]
    stored = json.loads(Path(path).read_text())
    by_label = {item.get("label"): item for item in stored.get("phases", [])}
    processes = {label: base._process(by_label.get(label), 9) for label in labels}
    invalid = [label for label in labels if not processes[label]["valid"]]
    return processes, invalid


def _session_for(environment, labels):
    return base._session(environment, labels)


def evaluate(phases, arm_specs):
    session = os.environ.get("R262_SESSION", "1")
    expected = S1_LABELS if session == "1" else S2_LABELS
    other_expected = S2_LABELS if session == "1" else S1_LABELS
    labels = list(arm_specs)
    by_label = {item.get("label"): item for item in phases}
    processes = {label: base._process(by_label.get(label), 9) for label in labels}
    invalid = [
        label
        for label in expected
        if label not in processes or not processes[label]["valid"]
    ]
    invalid += [label for label in labels if label not in expected]
    r259_processes, r259_invalid = _load(
        os.environ.get("R262_R259_ANALYSIS"), R259_LABELS
    )
    r261_processes, r261_invalid = _load(
        os.environ.get("R262_R261_ANALYSIS"), R261_LABELS
    )
    other_path = os.environ.get("R262_OTHER_ANALYSIS")
    other_processes, other_invalid = (
        _load(other_path, other_expected) if other_path else ({}, [])
    )
    stop_reason = base.base._stop_reason(phases)
    if (
        stop_reason
        or invalid
        or r259_invalid
        or r261_invalid
        or other_invalid
        or set(labels) != set(expected)
    ):
        return {
            "status": "VOID_AS_EXECUTED",
            "stop_reason": stop_reason or "UNEXECUTED_STATISTIC",
            "invalid_arms": invalid + r259_invalid + r261_invalid + other_invalid,
            "arm_values": processes,
            "reads": {"R262": {"outcome": "UNEXECUTED_STATISTIC"}},
            "grade_publishes": False,
            "percentage_from_round": "NOT_PUBLISHED",
            "reference_licence": "REFERENCE_LICENCE_WITHHELD",
            "session_label": f"R262-S{session}",
        }
    r259_session = _session_for(r259_processes, R259_LABELS)
    r261_session = _session_for(r261_processes, R261_LABELS)
    current_session = _session_for(processes, expected)
    sessions = {
        "R259": r259_session,
        "R261": r261_session,
        f"R262-S{session}": current_session,
    }
    all_values = (
        r259_session["plateau_medians_ms"]
        + r261_session["plateau_medians_ms"]
        + current_session["plateau_medians_ms"]
    )
    all_labels = list(R259_LABELS + R261_LABELS + expected)
    if other_path:
        other_session = _session_for(other_processes, other_expected)
        sessions[f"R262-S{2 if session == '1' else 1}"] = other_session
        all_values += other_session["plateau_medians_ms"]
        all_labels += list(other_expected)
        pool = base._stats(all_values)
        pool.update(
            {
                "labels": all_labels,
                "stall_count": sum(
                    session["stall_count"] for session in sessions.values()
                ),
                "status": "COMPLETE",
            }
        )
        outcome = pool["verdict"]
        partial_pool = None
    else:
        other_session = None
        partial_pool = base._stats(all_values)
        partial_pool.update({"labels": all_labels, "status": "PENDING_OTHER_SESSION"})
        pool = {
            "status": "PENDING_OTHER_SESSION",
            "n": len(all_values),
            "verdict": "PENDING_OTHER_SESSION",
        }
        outcome = "PENDING_OTHER_SESSION"
    mean_differences = {}
    session_items = list(sessions.items())
    for index, (left_name, left) in enumerate(session_items):
        for right_name, right in session_items[index + 1 :]:
            mean_differences[f"{left_name}_vs_{right_name}"] = abs(
                left["mean_ms"] - right["mean_ms"]
            )
    extreme_span = max(all_values) - min(all_values)
    read = {
        "pool": pool,
        "partial_pool": partial_pool,
        "sessions": sessions,
        "session_shift_quantities": {
            "difference_of_session_means_ms": mean_differences,
            "extreme_cross_session_span_ms": extreme_span,
            "application": "CLOUDY",
        },
        "outcome": outcome,
        "line_ms": base.LINE_MS,
        "three_sem_rule": True,
        "grade_publishes": False,
    }
    return {
        "status": "EVALUATED",
        "reads": {"R262": read},
        "arm_values": processes,
        "invalid_arms": invalid,
        "grade_publishes": False,
        "percentage_from_round": "NOT_PUBLISHED",
        "reference_licence": "REFERENCE_LICENCE_WITHHELD",
        "session_label": f"R262-S{session}",
    }


def terminal_report(phases, evaluation, log, all_labels):
    by_label = {item.get("label"): item for item in phases}
    for label in all_labels:
        item = by_label.get(label)
        if item is None:
            log(f"R262-TERMINAL-ARM phase={label} status=NOT_RUN")
            continue
        values = evaluation.get("arm_values", {}).get(label, {})
        identity = (item.get("identity") or {}).get("status", "NOT_EVALUABLE")
        log(
            f"R262-TERMINAL-ARM phase={label} rc={item.get('rc', 'NOT_RUN')} status={item.get('status', 'NOT_RUN')} identity={identity} plateau_ms={values.get('plateau_ms')} raw_median_ms={values.get('raw_median_ms')} stall_count={values.get('stall_count')} stall_indices={values.get('stall_indices')} slope_ms_per_rep={values.get('slope_ms_per_rep')} slope_se={values.get('slope_se')} t={values.get('t')} W15_ms={values.get('W15_ms')} W5_ms={values.get('W5_ms')} settled={values.get('settled')}"
        )
        if item.get("r255_repetitions") is not None:
            log(
                f"R262-TERMINAL-REPETITIONS phase={label} records={json.dumps(item.get('r255_repetitions', []), sort_keys=True)}"
            )
        if item.get("whole_process_dcache_stats"):
            log(
                f"R262-WHOLE-PROCESS phase={label} line={item['whole_process_dcache_stats']}"
            )
    for name, read in evaluation.get("reads", {}).items():
        log(f"R262-READ {name} {json.dumps(read, sort_keys=True)}")
    log(
        f"R262-RECONCILIATION requested_processes={len(all_labels)} delivered_processes={len(phases)}"
    )
    log("R262-PUBLICATION REFERENCE_LICENCE_WITHHELD")
