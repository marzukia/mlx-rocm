#!/usr/bin/env python3
"""Reproduce the R65 gate verdict and the first-rep byte bound."""

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CAP = 8589934592


def load(path):
    return json.loads(path.read_text())


def attempt_summary(number):
    directory = ROOT / f"attempt{number}"
    raw_path = (
        directory / "mistral-candidate-process1-raw" / "mistral-7b-unprofiled.json"
    )
    raw = load(raw_path)
    md5_line = (directory / "candidate.so.md5").read_text().split()
    rc_path = directory / "mistral-candidate-process1-run.rc"
    reps = [
        {
            key: record.get(key)
            for key in (
                "rep",
                "wall_ms",
                "hits",
                "inserts",
                "evictions",
                "cache_peak",
                "effective_cap",
                "resident_entries",
                "resident_bytes",
                "residency_headroom_bytes",
                "stream_sha",
                "error",
            )
        }
        for record in raw.get("reps", [])
    ]
    result = {
        "attempt": number,
        "source": raw.get("binary_source"),
        "wheel_so_md5": md5_line[0] if md5_line else None,
        "run_rc": int(rc_path.read_text().strip()) if rc_path.exists() else None,
        "complete": raw.get("complete"),
        "valid": raw.get("valid"),
        "steady": raw.get("steady"),
        "reps": reps,
        "output_gate": raw.get("output_gate"),
        "raw_path": str(raw_path.relative_to(ROOT)),
    }
    launch_error = directory / "probe-launch-error" / "mistral-7b-unprofiled.json"
    if launch_error.exists():
        result["probe_launch_error"] = load(launch_error).get("error")
    return result


def main():
    attempts = [attempt_summary(number) for number in (1, 2, 3)]
    trace_lines = (
        (ROOT / "attempt3" / "mistral-candidate-process1-run.log")
        .read_text()
        .splitlines()
    )
    insert_bytes = []
    for line in trace_lines:
        match = re.search(r"\[qmm-dcache-insert\] bytes=(\d+)", line)
        if match:
            insert_bytes.append(int(match.group(1)))
        if len(insert_bytes) == 219:
            break
    if len(insert_bytes) != 219:
        raise RuntimeError(f"expected 219 first-rep inserts, got {len(insert_bytes)}")
    ordered = sorted(insert_bytes)
    smallest_175 = sum(ordered[:175])
    smallest_200 = sum(ordered[:200])
    if smallest_175 != 8371830784:
        raise RuntimeError(f"trace bound mismatch: {smallest_175}")
    analysis = {
        "verdict": "G1_VOID_SUPERSEDED",
        "first_failure": "G1_VOID_SUPERSEDED",
        "gate_correction": {
            "status": "VOID_SUPERSEDED",
            "source_msgId": "1584054197039398965",
            "note": "Cloudy voided the sub-200 G1 condition; the memory-pressure evidence remains banked.",
        },
        "gate_status": {
            "G1": {
                "status": "VOID_SUPERSEDED",
                "reason": "R65_SUB_200_GATE_VOID_SUPERSEDED",
                "evidence_attempt": 2,
                "required": "steady hits >=200 per rep; inserts approximately 1-2; evictions approximately 0",
                "observed_steady": attempts[1]["steady"],
                "observed_rep1": (
                    attempts[1]["reps"][1] if len(attempts[1]["reps"]) > 1 else None
                ),
            },
            "G2": {"status": "NOT_RUN_AFTER_ORIGINAL_G1_STOP"},
            "G3": {"status": "NOT_RUN_AFTER_ORIGINAL_G1_STOP"},
            "G4": {
                "status": "NOT_RUN_AFTER_ORIGINAL_G1_STOP",
                "observed_allocation_failures": True,
            },
            "G5": {"status": "NOT_RUN_AFTER_ORIGINAL_G1_STOP"},
        },
        "trace_bound": {
            "first_rep_insert_count": len(insert_bytes),
            "first_rep_insert_bytes": sum(insert_bytes),
            "size_counts": {
                str(key): value for key, value in sorted(Counter(insert_bytes).items())
            },
            "smallest_175_entries_bytes": smallest_175,
            "smallest_200_entries_bytes": smallest_200,
            "effective_cap_bytes": CAP,
            "smallest_200_over_cap_bytes": smallest_200 - CAP,
            "conclusion": "The frozen byte cap cannot retain 200 of the 219 first-rep entries; the sub-200 G1 condition is VOID_SUPERSEDED and memory pressure remains open.",
        },
        "attempts": attempts,
        "prize_arithmetic": {
            "phi4_mini_current_ms": 153.0566,
            "phi4_mini_required_ms": 127.2232,
            "phi4_mini_remaining_ms": 25.83,
            "attention_candidate_ms": 18.79,
            "attention_verdict": "NECESSARY_BUT_NOT_SUFFICIENT",
            "other_class_ms": 23.2,
            "other_class_launches_per_rep": 1413,
        },
        "scope": {
            "pr": "NONE",
            "answer_key_change": "NONE",
            "precision_move": "NONE",
            "per_face_or_shape_branch": "NONE",
            "env_knob_dependence": "NONE",
            "attempts_used": 3,
            "probe_launch_errors": 1,
            "cap": "4 attempts x 120 s",
        },
    }
    (ROOT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n")
    print(
        json.dumps(
            {"verdict": analysis["verdict"], "trace_bound": analysis["trace_bound"]},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
