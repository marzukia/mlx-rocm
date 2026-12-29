#!/usr/bin/env python3
"""Combine two R263v3 sessions and evaluate the pre-registered reads."""

import importlib.util
import json
import math
import statistics
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "r263v3_eval_for_combine", Path(__file__).with_name("r263v3_eval.py")
)
evaluator = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluator)

EXPECTED_CORE_MD5 = "446b2524e095173b0aa5e4412bebf499"
EXPECTED_STUB_MD5 = "a6ad2cbba8ebd38b34baab9243d64b91"


class AllocationFailure(Exception):
    def __init__(self, label, error):
        self.label = label
        self.error = error
        super().__init__(f"{label}: {error}")


class SessionFailure(Exception):
    pass


class InstrumentFailure(SessionFailure):
    pass


class SwitchFailure(SessionFailure):
    pass


def _mean(values):
    return statistics.mean(values) if values else None


def _se(values):
    return statistics.stdev(values) / (len(values) ** 0.5) if len(values) > 1 else 0.0


def _sign(value):
    return (value > 0) - (value < 0)


def _windows(records):
    walls = [
        record["wall_ms"]
        for record in records
        if not record.get("cold") and isinstance(record.get("wall_ms"), (int, float))
    ]
    raw_median = statistics.median(walls) if walls else None
    cutoff = 1.5 * raw_median if raw_median is not None else None
    plateau = [
        wall
        for index, wall in enumerate(walls)
        if 19 <= index < 60 and (cutoff is None or wall <= cutoff)
    ]
    early = [
        wall
        for index, wall in enumerate(walls)
        if 2 <= index < 12 and (cutoff is None or wall <= cutoff)
    ]
    return walls, plateau, early


def _load_session(path):
    root = path.parent
    analysis = json.loads(path.read_text())
    plan = json.loads((root / "run-plan.json").read_text())
    expected = set(plan["arm_specs"])
    phases = analysis.get("phases", [])
    labels = {item.get("label") for item in phases}
    if labels != expected or len(phases) != len(expected):
        raise SessionFailure(
            f"SESSION_LABEL_MISMATCH {path}: {sorted(labels)} != {sorted(expected)}"
        )
    plan_probe = plan.get("record_probe") or {}
    ledger_path = root / "WITNESS-LEDGER.json"
    if not ledger_path.exists():
        raise InstrumentFailure(f"V1 missing WITNESS-LEDGER.json: {ledger_path}")
    ledger = json.loads(ledger_path.read_text())
    ledger_processes = ledger.get("processes") or {}
    metrics = {}
    plateau_values = {}
    early_values = {}
    release_checks = {}
    stream_values = {}
    for item in phases:
        label = item["label"]
        log_path = root / f"{label}.log"
        tracked = item.get("r263v3_tracked_witness") or {}
        executed = item.get("r263v3_executed_witness") or {}
        exit_witness = item.get("r263v3_exit_witness") or {}
        if not plan_probe or not tracked or not executed or not exit_witness:
            raise InstrumentFailure(
                f"V1 {label}: missing executed/tracked/exit witness; rc={item.get('rc')}; log={log_path}"
            )
        if (
            tracked.get("tracked_probe_match") is not True
            or tracked.get("record_head") != plan_probe.get("record_head")
            or tracked.get("tracked_probe_md5") != plan_probe.get("tracked_probe_md5")
            or executed.get("probe_md5") != tracked.get("tracked_probe_md5")
            or exit_witness.get("source_md5_at_exit")
            != tracked.get("tracked_probe_md5")
        ):
            raise InstrumentFailure(
                f"V1 {label}: instrument fork or exit digest mismatch; rc={item.get('rc')}; log={log_path}"
            )
        if evaluator.base._class(item) != "valid":
            error = str(item.get("error") or "")
            if "-OFF-" in label and any(
                token in error.upper() for token in ("ALLOCATION", "MEMORY", "OOM")
            ):
                raise AllocationFailure(label, error)
            raise SessionFailure(
                f"V1 {label}: invalid arm rc={item.get('rc')} error={error}; log={log_path}"
            )
        item_metrics = evaluator._metrics(item)
        records = item.get("r255_repetitions") or []
        ledger_records = (ledger_processes.get(label) or {}).get("records") or []
        if len(ledger_records) != 61:
            raise InstrumentFailure(
                f"V1 {label}: WITNESS-LEDGER record count={len(ledger_records)}; log={log_path}"
            )
        for record, ledger_record in zip(records, ledger_records):
            for key in (
                "rep",
                "release_call_count",
                "cache_memory_before_region_bytes",
                "cache_memory_after_region_bytes",
                "stream_sha",
                "wall_ms",
            ):
                if record.get(key) != ledger_record.get(key):
                    raise SessionFailure(
                        f"V1 {label}: WITNESS-LEDGER schema mismatch on rep={record.get('rep')} field={key}; log={log_path}"
                    )
        walls, plateau, early = _windows(records)
        if item_metrics["steady_repetitions"] != 60 or len(walls) != 60:
            raise SessionFailure(
                f"V1 {label}: steady repetitions={len(walls)}; log={log_path}"
            )
        metrics[label] = item_metrics
        plateau_values[label] = plateau
        early_values[label] = early
        expected_release_count = 1 if "-OFF-" in label else 2
        counts = [record.get("release_call_count") for record in records]
        before = [record.get("cache_memory_before_region_bytes") for record in records]
        after = [record.get("cache_memory_after_region_bytes") for record in records]
        if (
            len(records) != 61
            or len(counts) != 61
            or any(count != expected_release_count for count in counts)
        ):
            raise SwitchFailure(
                f"V2 {label}: expected {expected_release_count} releases on 61 records; observed={sorted(set(counts))}; log={log_path}"
            )
        if any(not isinstance(value, int) for value in before + after):
            raise SwitchFailure(
                f"V2 {label}: missing outside-region memory witness; log={log_path}"
            )
        if "-OFF-" not in label and any(
            after_value > before_value
            for before_value, after_value in zip(before, after)
        ):
            raise SwitchFailure(
                f"V2 {label}: after-region memory exceeds pre-region memory; log={log_path}"
            )
        streams = {
            record.get("stream_sha")
            for record in records
            if not record.get("cold") and record.get("stream_sha")
        }
        banked_stream = (
            (item.get("output_gate") or {}).get("identity_1token") or {}
        ).get("stream_sha")
        if len(streams) != 1 or banked_stream not in streams:
            raise SessionFailure(f"V3 {label}: output stream mismatch; log={log_path}")
        stream_values[label] = next(iter(streams))
        release_checks[label] = {
            "expected_release_count_per_repetition": expected_release_count,
            "observed_release_count_per_repetition": sorted(set(counts)),
            "release_records": len(counts),
            "outside_region_memory_reads": len(after),
            "after_at_or_below_before": all(
                after_value <= before_value
                for before_value, after_value in zip(before, after)
            ),
            "stream_sha": next(iter(streams)),
            "tracked_probe_md5": tracked.get("tracked_probe_md5"),
            "record_head": tracked.get("record_head"),
        }
    all_streams = set(stream_values.values())
    if len(all_streams) != 1:
        raise SessionFailure(f"V3 cross-arm stream mismatch: {sorted(all_streams)}")
    return {
        "root": root,
        "analysis": analysis,
        "plan": plan,
        "metrics": metrics,
        "plateau_values": plateau_values,
        "early_values": early_values,
        "release_checks": release_checks,
        "stream_values": stream_values,
    }


def _group(sessions, labels, field):
    values = []
    process_means = []
    for session in sessions:
        for label in labels:
            if label in session[field]:
                values.extend(session[field][label])
                process_means.append(session["metrics"][label]["plateau_mean_ms"])
    return {
        "n": len(values),
        "mean_ms": _mean(values),
        "se_ms": _se(values),
        "process_means_ms": process_means,
        "process_mean_ms": _mean(process_means),
        "process_se_ms": _se(process_means),
        "process_spread_ms": (
            max(process_means) - min(process_means) if process_means else None
        ),
        "values_ms": values,
    }


def _control(sessions, labels):
    first = sessions[0]["metrics"][labels[0]]
    second = sessions[1]["metrics"][labels[1]]
    first_mean = first["plateau_mean_ms"]
    second_mean = second["plateau_mean_ms"]
    difference = abs(first_mean - second_mean)
    repetition_se = math.sqrt(
        first["plateau_se_ms"] ** 2 + second["plateau_se_ms"] ** 2
    )
    process_se = _se([first_mean, second_mean])
    return {
        "processes": labels,
        "difference_ms": difference,
        "repetition_se_ms": repetition_se,
        "three_se_repetition_ms": 3 * repetition_se,
        "process_se_ms": process_se,
        "three_se_process_ms": 3 * process_se,
    }


def _failure(outcome, error, gate=None):
    result = {
        "status": "EVALUATED",
        "outcome": outcome,
        "verdict_application": "CLOUDY",
        "grade_publishes": False,
        "percentage_from_round": "NOT_PUBLISHED",
        "reference_licence": "REFERENCE_LICENCE_WITHHELD",
        "frozen_anchor_context": "79.690850 per cent",
        "error": str(error),
        "reads": {},
    }
    if gate:
        result["gate"] = gate
    return result


def combine(session1_path, session2_path):
    try:
        sessions = [
            _load_session(Path(session1_path)),
            _load_session(Path(session2_path)),
        ]
    except AllocationFailure as failure:
        return _failure("OFF_DIES", failure.error, "OFF_DIES")
    except SwitchFailure as failure:
        return _failure("SWITCH_STATE_UNPROVEN", failure, "V2")
    except InstrumentFailure as failure:
        return _failure("VOID_AS_EXECUTED", failure, "V1")
    except SessionFailure as failure:
        return _failure("UNCLASSIFIED", failure, "V1_V3")

    on_labels = ["R263V3-ON-1", "R263V3-ON-2"]
    off_labels = ["R263V3-OFF-1", "R263V3-OFF-2"]
    on_group = _group(sessions, on_labels, "plateau_values")
    off_group = _group(sessions, off_labels, "plateau_values")
    on_early = _group(sessions, on_labels, "early_values")
    off_early = _group(sessions, off_labels, "early_values")
    difference = on_group["mean_ms"] - off_group["mean_ms"]
    repetition_se = math.sqrt(on_group["se_ms"] ** 2 + off_group["se_ms"] ** 2)
    process_se = math.sqrt(
        on_group["process_se_ms"] ** 2 + off_group["process_se_ms"] ** 2
    )
    three_se_repetition = 3 * repetition_se
    three_se_process = 3 * process_se
    on_control = _control(sessions, on_labels)
    off_control = _control(sessions, off_labels)
    same_state_limit = max(on_control["difference_ms"], off_control["difference_ms"])
    v4_pass = abs(difference) > same_state_limit
    round_values = []
    for round_name, on_label, off_label in (
        ("round1", "R263V3-ON-1", "R263V3-OFF-1"),
        ("round2", "R263V3-ON-2", "R263V3-OFF-2"),
    ):
        session = sessions[0 if round_name == "round1" else 1]
        on_mean = session["metrics"][on_label]["plateau_mean_ms"]
        off_mean = session["metrics"][off_label]["plateau_mean_ms"]
        round_values.append(
            {
                "round": round_name,
                "on_minus_off_ms": on_mean - off_mean,
                "direction": _sign(on_mean - off_mean),
            }
        )
    split_rounds = round_values[0]["direction"] != round_values[1]["direction"]
    v5_pass = not split_rounds
    off_delta = off_early["mean_ms"] - off_group["mean_ms"]
    off_delta_repetition_se = math.sqrt(
        off_early["se_ms"] ** 2 + off_group["se_ms"] ** 2
    )
    off_process_deltas = [
        session["metrics"][label]["early_minus_plateau_delta_ms"]
        for session in sessions
        for label in off_labels
        if label in session["metrics"]
    ]
    off_delta_process_se = _se(off_process_deltas)
    off_flat = (
        abs(off_delta) <= off_delta_repetition_se
        and abs(off_delta) <= off_delta_process_se
    )
    three_se_pass = difference >= three_se_repetition and difference >= three_se_process
    attributed = (
        v4_pass and v5_pass and difference >= 1.5 and three_se_pass and off_flat
    )
    excluded = (
        v4_pass
        and v5_pass
        and abs(difference) < repetition_se
        and abs(difference) < process_se
    )
    control_weak = not v4_pass
    if attributed:
        outcome = "RELEASE_ATTRIBUTED"
    elif excluded:
        outcome = "RELEASE_EXCLUDED"
    elif not v5_pass:
        outcome = "UNRESOLVED_SPLIT_ROUNDS"
    elif control_weak:
        outcome = "UNRESOLVED_CONTROL_WEAK"
    else:
        outcome = "UNCLASSIFIED"
    reads = {
        "release_attributed": {
            "condition_met": attributed,
            "outcome": "RELEASE_ATTRIBUTED" if attributed else "NOT_MET",
        },
        "release_excluded": {
            "condition_met": excluded,
            "outcome": "RELEASE_EXCLUDED" if excluded else "NOT_MET",
        },
        "off_dies": {"condition_met": False, "outcome": "NOT_MET"},
        "switch_state_unproven": {"condition_met": False, "outcome": "NOT_MET"},
        "unresolved_control_weak": {
            "condition_met": control_weak,
            "outcome": "UNRESOLVED_CONTROL_WEAK" if control_weak else "NOT_MET",
        },
        "unresolved_split_rounds": {
            "condition_met": not v5_pass,
            "outcome": "UNRESOLVED_SPLIT_ROUNDS" if not v5_pass else "NOT_MET",
        },
        "fall_through": {
            "condition_met": not (
                attributed or excluded or control_weak or not v5_pass
            ),
            "outcome": (
                "UNCLASSIFIED"
                if not (attributed or excluded or control_weak or not v5_pass)
                else "NOT_MET"
            ),
        },
    }
    return {
        "status": "EVALUATED",
        "outcome": outcome,
        "verdict_application": "CLOUDY",
        "grade_publishes": False,
        "percentage_from_round": "NOT_PUBLISHED",
        "reference_licence": "REFERENCE_LICENCE_WITHHELD",
        "frozen_anchor_context": "79.690850 per cent",
        "gates": {
            "V1": "PASS",
            "V2": "PASS",
            "V3": "PASS",
            "V4": v4_pass,
            "V5": v5_pass,
        },
        "on_group": on_group,
        "off_group": off_group,
        "on_early": on_early,
        "off_early": off_early,
        "on_minus_off_ms": difference,
        "repetition_se_ms": repetition_se,
        "process_se_ms": process_se,
        "three_se_repetition_ms": three_se_repetition,
        "three_se_process_ms": three_se_process,
        "three_se_pass": three_se_pass,
        "same_state_limit_ms": same_state_limit,
        "off_early_minus_plateau_ms": off_delta,
        "off_early_minus_plateau_repetition_se_ms": off_delta_repetition_se,
        "off_early_minus_plateau_process_se_ms": off_delta_process_se,
        "off_flat": off_flat,
        "control": {"on": on_control, "off": off_control},
        "round_values": round_values,
        "release_checks": {
            label: session["release_checks"][label]
            for session in sessions
            for label in session["release_checks"]
        },
        "stream_values": {
            label: session["stream_values"][label]
            for session in sessions
            for label in session["stream_values"]
        },
        "reads": reads,
        "source_analyses": [
            str(session["root"] / "analysis.json") for session in sessions
        ],
    }


def main(argv):
    if len(argv) not in (3, 4):
        print(
            "usage: r263v3_combine.py SESSION1_ANALYSIS SESSION2_ANALYSIS [OUTPUT]",
            file=sys.stderr,
        )
        return 2
    result = combine(argv[1], argv[2])
    output = (
        Path(argv[3])
        if len(argv) == 4
        else Path(argv[1]).parent / "analysis-combined.json"
    )
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "outcome": result["outcome"],
                "on_minus_off_ms": result.get("on_minus_off_ms"),
                "repetition_se_ms": result.get("repetition_se_ms"),
                "process_se_ms": result.get("process_se_ms"),
                "three_se_repetition_ms": result.get("three_se_repetition_ms"),
                "three_se_process_ms": result.get("three_se_process_ms"),
                "control": result.get("control"),
                "reads": result["reads"],
                "output": str(output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
