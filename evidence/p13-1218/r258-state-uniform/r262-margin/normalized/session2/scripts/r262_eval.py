#!/usr/bin/env python3
"""Evaluate R262 sessions and the 25-process pooled margin."""

import importlib.util
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
_spec = importlib.util.spec_from_file_location(
    "r261_eval_for_r262", Path(__file__).with_name("r261_eval.py")
)
margin = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(margin)

LINE_MS = margin.LINE_MS
R259_LABELS = tuple(f"R259-BASE-{index}" for index in range(1, 6))
R261_LABELS = tuple(f"R261-{index}" for index in range(1, 6))


def _labels(session):
    first, count = (1, 8) if session == "1" else (9, 7)
    return tuple(f"R262-{index}" for index in range(first, first + count))


def _analysis_phases(path):
    if not path or not Path(path).is_file():
        return []
    try:
        return json.loads(Path(path).read_text()).get("phases") or []
    except (OSError, json.JSONDecodeError):
        return []


def _root_phases(root):
    if not root or not Path(root).is_dir():
        return []
    phases = []
    for path in sorted(Path(root).glob("R262-*.json")):
        try:
            phases.append(json.loads(path.read_text()))
        except (OSError, json.JSONDecodeError):
            continue
    return phases


def _group(name, labels, phases):
    by_label = {item.get("label"): item for item in phases if isinstance(item, dict)}
    processes = {label: margin._process(by_label.get(label), 9) for label in labels}
    invalid = [label for label in labels if not processes[label]["valid"]]
    result = {
        "name": name,
        "labels": list(labels),
        "valid": not invalid,
        "invalid_arms": invalid,
    }
    if not invalid:
        result["stats"] = margin._session(processes, labels)
    return result


def _void(phases, arm_values, invalid, stop_reason):
    return {
        "status": "VOID_AS_EXECUTED",
        "stop_reason": stop_reason or "UNEXECUTED_STATISTIC",
        "invalid_arms": invalid,
        "arm_values": arm_values,
        "reads": {"R262": {"outcome": "UNEXECUTED_STATISTIC", "invalid_arms": invalid}},
        "grade_publishes": False,
        "percentage_from_round": "NOT_PUBLISHED",
        "reference_licence": "REFERENCE_LICENCE_WITHHELD",
        "session_label": os.environ.get("R258_SESSION_LABEL", "R262"),
    }


def evaluate(phases, arm_specs):
    session = os.environ.get("R262_SESSION", "1")
    if session not in {"1", "2"}:
        return _void(phases, {}, list(arm_specs), "R262_SESSION_INVALID")
    labels = list(arm_specs)
    by_label = {item.get("label"): item for item in phases if isinstance(item, dict)}
    current = {label: margin._process(by_label.get(label), 9) for label in labels}
    invalid = [label for label in labels if not current[label]["valid"]]
    stop_reason = margin.base._stop_reason(phases)
    if stop_reason or invalid:
        return _void(phases, current, invalid, stop_reason)

    root1 = os.environ.get("R262_SESSION1_ROOT")
    root2 = os.environ.get("R262_SESSION2_ROOT")
    group_inputs = (
        ("R259", R259_LABELS, _analysis_phases(os.environ.get("R262_R259_ANALYSIS"))),
        ("R261", R261_LABELS, _analysis_phases(os.environ.get("R262_R261_ANALYSIS"))),
        ("R262-1", _labels("1"), phases if session == "1" else _root_phases(root1)),
        ("R262-2", _labels("2"), phases if session == "2" else _root_phases(root2)),
    )
    groups = [
        _group(name, group_labels, group_phases)
        for name, group_labels, group_phases in group_inputs
    ]
    valid_groups = [group for group in groups if group["valid"]]
    values = [
        value
        for group in valid_groups
        for value in group["stats"]["plateau_medians_ms"]
    ]
    pooled = margin._stats(values)
    pooled["labels"] = [label for group in valid_groups for label in group["labels"]]
    pooled["expected_n"] = 25
    pooled["complete"] = len(valid_groups) == 4 and len(values) == 25
    pooled["partial_verdict"] = pooled["verdict"]
    if not pooled["complete"]:
        pooled["verdict"] = "UNEXECUTED_STATISTIC"

    means = [group["stats"]["mean_ms"] for group in valid_groups]
    mean_difference = max(means) - min(means) if len(means) > 1 else None
    extreme_span = max(values) - min(values) if len(values) > 1 else None
    session_shift = {
        "difference_of_session_means_ms": mean_difference,
        "extreme_cross_session_span_ms": extreme_span,
        "condition_met": extreme_span > 2 if extreme_span is not None else False,
        "label": "BOTH_QUANTITIES_PRINTED",
        "verdict_application": "NONE",
    }
    outcome = pooled["verdict"] if pooled["complete"] else "UNEXECUTED_STATISTIC"
    read = {
        "pool": pooled,
        "sessions": {group["name"]: group for group in groups},
        "session_shift": session_shift,
        "outcome": outcome,
        "pooled_verdict": pooled["verdict"],
        "line_ms": LINE_MS,
        "three_sem_rule": True,
        "grade_publishes": False,
    }
    return {
        "status": "EVALUATED",
        "reads": {"R262": read},
        "arm_values": current,
        "invalid_arms": invalid,
        "session_invalid_arms": {
            group["name"]: group["invalid_arms"]
            for group in groups
            if not group["valid"]
        },
        "grade_publishes": False,
        "percentage_from_round": "NOT_PUBLISHED",
        "reference_licence": "REFERENCE_LICENCE_WITHHELD",
        "session_label": os.environ.get("R258_SESSION_LABEL", "R262"),
    }


def terminal_report(phases, evaluation, log, all_labels):
    by_label = {item.get("label"): item for item in phases if isinstance(item, dict)}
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
    read = evaluation.get("reads", {}).get("R262", {})
    shift = read.get("session_shift", {})
    pool = read.get("pool", {})
    log(
        f"R262-SESSION-SHIFT difference_of_session_means_ms={shift.get('difference_of_session_means_ms')} extreme_cross_session_span_ms={shift.get('extreme_cross_session_span_ms')}"
    )
    log(
        f"R262-RECONCILIATION requested_processes={len(all_labels)} delivered_processes={len(phases)} pooled_n={pool.get('n')} pooled_complete={pool.get('complete')}"
    )
    log("R262-PUBLICATION REFERENCE_LICENCE_WITHHELD")
