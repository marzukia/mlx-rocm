#!/usr/bin/env python3
"""Reproduce the R34 phase summary from the preserved FAPHASE log."""

import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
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
PER_CALL = 128
WARMUP_CALLS = 2


def main():
    lines = (ROOT / "arm/logs/timed.log").read_text(errors="replace").splitlines()
    rows = []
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
    if len(rows) != 640:
        raise RuntimeError(f"expected 640 rows, got {len(rows)}")
    measured = rows[WARMUP_CALLS * PER_CALL :]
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
        group = measured_shares[rep * PER_CALL : (rep + 1) * PER_CALL]
        per_rep.append(
            {
                "rep": rep,
                "median_column_shares_percent": [
                    statistics.median(row[index] for row in group)
                    for index in range(10)
                ],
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
    admission = json.loads((ROOT / "results/admission.json").read_text())
    probe = json.loads((ROOT / "arm/raw/timed/result.json").read_text())
    summary = {
        "status": "R34_PHASE_MIX_SUMMARY",
        "scope": {
            "aggregation": "aggregate across workgroups",
            "cycles": "cycles_not_wall",
            "print": "block-0-only",
            "warmup_calls_excluded": WARMUP_CALLS,
            "measured_reps": 3,
            "rows_per_call": PER_CALL,
            "measured_rows": len(measured),
        },
        "canary": {
            "absolute_column": 136,
            "all_640_rows_zero": all(row[8] == 0 for row in rows),
            "measured_rows_zero": all(row[8] == 0 for row in measured),
        },
        "wheel_pin_status": (
            "ADMISSION_PASS" if admission.get("pass") else "NON_GRADED_ROUTE"
        ),
        "admission": admission,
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
    output = ROOT / "arm/results/phase-summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print("R34-FAPHASE-ROWS", len(rows))
    print("R34-ZERO-BASE-CANARY", json.dumps(summary["canary"], sort_keys=True))
    print("R34-CLASS-MEDIAN-SHARES", json.dumps(class_medians, sort_keys=True))
    print("R34-NAMED-FINDINGS", json.dumps(named, sort_keys=True))
    print("R34-TARGET", target)
    print("R34-WHEEL-PIN-STATUS", summary["wheel_pin_status"])


if __name__ == "__main__":
    main()
