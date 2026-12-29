#!/usr/bin/env python3
"""Admission and annotated phase analysis for the corrected R34 session."""

import csv
import json
import re
import statistics
import sys
from pathlib import Path

NAMES = [
    "Q+K stage",
    "S GEMM",
    "S store + flush",
    "softmax",
    "rescale",
    "P convert",
    "V stage",
    "O GEMM",
    "block sync",
    "finalize",
]
FBANK = [0.05, 21.26, 2.82, 20.05, 10.77, 9.55, 30.52, 0.42, 0.00, 4.56]
EXPECTED_STREAM_1 = "3cb65cad26f0a517"
EXPECTED_STREAM_8 = "adc48af7fc0a03dc"
EXPECTED_LOGITS = "db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4"


def trace_rows(root):
    rows = []
    for path in sorted(root.rglob("*kernel_trace.csv")):
        with path.open(newline="", errors="replace") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def wmma_in_window(rows, record):
    selected = []
    for row in rows:
        name = row.get("Kernel_Name") or ""
        if "kernel_sdpa_flash_wmma" not in name:
            continue
        try:
            stamp = int(row.get("Start_Timestamp", "0"))
        except ValueError:
            continue
        if (
            record.get("start_ns") is not None
            and record.get("end_ns") is not None
            and record["start_ns"] <= stamp <= record["end_ns"]
        ):
            selected.append(row)
    return selected


def admission(root):
    payload = json.loads((root / "raw/admission/result.json").read_text())
    env = (root / "results/admission.env").read_text()
    rc = int(re.search(r"^rc=(\d+)$", env, re.MULTILINE).group(1))
    rows = trace_rows(root / "traces/admission")
    records = payload.get("reps", [])
    counts = [len(wmma_in_window(rows, record)) for record in records]
    steady = [
        record["wall_ms"]
        for record in records
        if not record.get("cold") and "wall_ms" in record
    ]
    median = statistics.median(steady) if steady else None
    gate = payload.get("output_gate", {})
    streams_ok = bool(records) and all(
        record.get("stream_sha") == EXPECTED_STREAM_1 for record in records
    )
    wall_ok = median is not None and abs(median - 145.0205) <= 5.454
    passed = bool(
        rc == 0
        and payload.get("valid")
        and gate.get("pass")
        and gate.get("stream_sha") == EXPECTED_STREAM_8
        and gate.get("logits_sha256") == EXPECTED_LOGITS
        and streams_ok
        and wall_ok
    )
    result = {
        "pass": passed,
        "rc": rc,
        "wheel_md5": payload.get("wheel_md5"),
        "repo_head": payload.get("repo_head"),
        "steady_walls_ms": steady,
        "steady_median_ms": median,
        "graded_wall_ms": 145.0205,
        "wall_tolerance_ms": 5.454,
        "wall_pass": wall_ok,
        "streams_pass": streams_ok,
        "output_gate": gate,
        "in_model_wmma_launch_counts": counts,
        "required_graded_pass_launches": 31,
        "launch_count_pass": bool(counts) and all(count == 31 for count in counts),
        "probe_valid": payload.get("valid"),
    }
    (root / "results/admission-gate.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    print("R34-ADMISSION-GATE", json.dumps(result, sort_keys=True))
    return 0 if passed else 2


def final(root):
    admission_gate = json.loads((root / "results/admission-gate.json").read_text())
    probe = json.loads((root / "raw/probe/result.json").read_text())
    lines = (root / "logs/probe.log").read_text(errors="replace").splitlines()
    rows = []
    original_lines = []
    for line in lines:
        if not line.startswith("FAPHASE "):
            continue
        match = re.match(r"^FAPHASE D=(\d+) qL=(\d+) kL=(\d+):\s*(.*)$", line)
        if not match:
            raise RuntimeError(f"parse failure: {line}")
        values = [float(value) for value in match.group(4).split()]
        if len(values) != 10:
            raise RuntimeError(f"expected 10 columns: {line}")
        rows.append(values)
        original_lines.append(line)
    if len(rows) != 640:
        raise RuntimeError(f"expected 640 FAPHASE rows, got {len(rows)}")
    canary_pass = all(row[8] == 0.0 for row in rows)
    if not canary_pass:
        void = {
            "status": "MIX_VOID_UNINITIALIZED_BUFFER",
            "canary_pass": False,
            "nonzero_rows": [index for index, row in enumerate(rows) if row[8] != 0.0],
            "shares_banked": False,
        }
        (root / "results/phase-summary.json").write_text(
            json.dumps(void, indent=2, sort_keys=True) + "\n"
        )
        print("R34-MIX-VOID_UNINITIALIZED_BUFFER", json.dumps(void, sort_keys=True))
        return 2
    probe_rows = trace_rows(root / "traces/probe")
    probe_counts = [
        len(wmma_in_window(probe_rows, record)) for record in probe.get("records", [])
    ]
    in_model_counts = admission_gate.get("in_model_wmma_launch_counts", [])
    probe_launch = statistics.median(probe_counts) if probe_counts else None
    in_model_launch = statistics.median(in_model_counts) if in_model_counts else None
    annotated = []
    for index, (line, values) in enumerate(zip(original_lines, rows)):
        annotated.append(
            {
                "row": index,
                "probe_line": line,
                "D": int(re.match(r"^FAPHASE D=(\d+)", line).group(1)),
                "qL": int(re.match(r"^FAPHASE D=\d+ qL=(\d+)", line).group(1)),
                "kL": int(re.match(r"^FAPHASE D=\d+ qL=\d+ kL=(\d+)", line).group(1)),
                "cycles": values,
                "column_136": values[8],
                "probe_call_launches": probe_launch,
                "in_model_graded_pass_launches": in_model_launch,
                "causal_mask": "absent",
                "shape": "NON_CAUSAL_SHAPE",
                "wheel_pin_status": (
                    "ADMISSION_PASS"
                    if admission_gate.get("pass")
                    else "NON_GRADED_ROUTE"
                ),
                "scope": "aggregate across workgroups; cycles not wall",
            }
        )
    with (root / "results/annotated-faphase.jsonl").open("w") as handle:
        for row in annotated:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    per_call = 128
    warmup = 2
    measured = rows[warmup * per_call :]
    if len(measured) != 384:
        raise RuntimeError(f"expected 384 measured rows, got {len(measured)}")

    def shares(row):
        total = sum(row)
        return [100 * value / total for value in row] if total else [0.0] * 10

    measured_shares = [shares(row) for row in measured]
    median_columns = [
        statistics.median(row[index] for row in measured_shares) for index in range(10)
    ]
    per_rep = []
    for rep in range(3):
        group = measured_shares[rep * per_call : (rep + 1) * per_call]
        per_rep.append(
            {
                "rep": rep,
                "median_column_shares_percent": [
                    statistics.median(row[index] for row in group)
                    for index in range(10)
                ],
                "shape": "NON_CAUSAL_SHAPE",
            }
        )
    classes = {
        "QK_pipeline": [1, 3, 4, 5],
        "PV_accumulation": [6, 7],
        "staging_finalize": [0, 2, 8, 9],
    }
    class_medians = {
        name: statistics.median(
            sum(row[index] for index in indices) for row in measured_shares
        )
        for name, indices in classes.items()
    }
    movements = [median_columns[index] - bank for index, bank in enumerate(FBANK)]
    named = [
        {"column": index, "phase": NAMES[index], "movement_points": movements[index]}
        for index in range(10)
        if abs(movements[index]) > 10
    ]
    single = [
        {"column": index, "phase": NAMES[index], "share_percent": median_columns[index]}
        for index in range(10)
        if median_columns[index] >= 40
    ]
    class_targets = [
        {"class": name, "share_percent": value}
        for name, value in class_medians.items()
        if value >= 40
    ]
    target = (
        "QK_PIPELINE"
        if not single and not class_targets
        else (single[0]["phase"] if single else class_targets[0]["class"])
    )
    summary = {
        "status": "R34_CORRECTED_PHASE_MIX_SUMMARY",
        "scope": {
            "aggregation": "aggregate across workgroups",
            "cycles": "cycles_not_wall",
            "print": "block-0-only thread prints, not launch counts",
            "warmup_calls_excluded": warmup,
            "measured_reps": 3,
            "rows_per_call": per_call,
            "measured_rows": len(measured),
            "shape": "NON_CAUSAL_SHAPE",
        },
        "canary": {
            "absolute_column": 136,
            "all_640_rows_zero": canary_pass,
            "measured_rows_zero": all(row[8] == 0 for row in measured),
        },
        "wheel_pin_status": (
            "ADMISSION_PASS" if admission_gate.get("pass") else "NON_GRADED_ROUTE"
        ),
        "admission": admission_gate,
        "launch_count_comparison": {
            "probe_call_launches": probe_counts,
            "in_model_graded_pass_launches": in_model_counts,
            "faphase_rows_per_probe_call": per_call,
            "note": "FAPHASE rows are block-0 thread prints; WMMA trace rows are launch counts",
        },
        "causal_mask": "absent",
        "shape": "NON_CAUSAL_SHAPE",
        "median_column_shares_percent": dict(zip(NAMES, median_columns)),
        "per_rep_median_column_shares_percent": per_rep,
        "class_median_shares_percent": class_medians,
        "fbank_comparison": {
            "bank": "evidence/fbank-1218/report.md",
            "bank_columns_percent": FBANK,
            "movement_points": movements,
            "named_findings_over_10_points": named,
        },
        "single_column_at_or_above_40_percent": single,
        "classes_at_or_above_40_percent": class_targets,
        "target": target,
        "probe_walls_ms": probe["walls_ms"],
        "probe_median_ms": probe["median_ms"],
        "wall_caveat": "probe walls are direct-attention walls, not the graded full-model wall; cycles are not wall",
    }
    (root / "results/phase-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print("R34-CANARY-PASS", json.dumps(summary["canary"], sort_keys=True))
    print(
        "R34-LAUNCH-COUNT-COMPARISON",
        json.dumps(summary["launch_count_comparison"], sort_keys=True),
    )
    print("R34-CLASS-MEDIAN-SHARES", json.dumps(class_medians, sort_keys=True))
    print("R34-NAMED-FINDINGS", json.dumps(named, sort_keys=True))
    print("R34-TARGET", target)
    print("R34-WHEEL-PIN-STATUS", summary["wheel_pin_status"])
    return 0


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in {"admission", "final"}:
        raise SystemExit("usage: r34_session_tools.py admission|final SESSION_DIR")
    root = Path(sys.argv[2])
    return admission(root) if sys.argv[1] == "admission" else final(root)


if __name__ == "__main__":
    sys.exit(main())
