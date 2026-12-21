#!/usr/bin/env python3
"""Validate and summarize the R35 unprofiled in-model arm."""

import json
import re
import statistics
import sys
from pathlib import Path

NAMES = ["Q+K stage", "S GEMM", "S store + flush", "softmax", "rescale", "P convert", "V stage", "O GEMM", "block sync", "finalize"]
FBANK = [0.05, 21.26, 2.82, 20.05, 10.77, 9.55, 30.52, 0.42, 0.00, 4.56]
ROWS_PER_LAUNCH = 128
EXPECTED_FUSED = 31
EXPECTED_DECODE = 64
EXPECTED_LOGSUMEXP = 2


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: r35_analyze.py SESSION_DIR")
    root = Path(sys.argv[1])
    lines = (root / "logs/arm.log").read_text(errors="replace").splitlines()
    rep_rows = {0: [], 1: [], 2: []}
    all_rows = []
    current = None
    for line in lines:
        start = re.match(r"^R35-REP-START rep=(\d+)$", line)
        if start:
            current = int(start.group(1))
            continue
        if re.match(r"^R35-REP-END rep=\d+", line):
            current = None
            continue
        if not line.startswith("FAPHASE "):
            continue
        match = re.match(r"^FAPHASE D=(\d+) qL=(\d+) kL=(\d+):\s*(.*)$", line)
        if not match:
            raise RuntimeError(f"parse failure: {line}")
        values = [float(value) for value in match.group(4).split()]
        if len(values) != 10:
            raise RuntimeError(f"expected 10 columns: {line}")
        all_rows.append(values)
        if current is not None:
            rep_rows[current].append(values)
    canary_pass = bool(all_rows) and all(row[8] == 0.0 for row in all_rows)
    records = {}
    metadata = []
    structure_pass = canary_pass
    for rep in range(3):
        path = root / f"raw/rep-{rep}/result.json"
        if not path.exists():
            structure_pass = False
            continue
        record = json.loads(path.read_text())
        records[rep] = record
        rows = rep_rows[rep]
        if len(rows) % ROWS_PER_LAUNCH:
            structure_pass = False
        final_rows = [rows[index * ROWS_PER_LAUNCH + ROWS_PER_LAUNCH - 1] for index in range(len(rows) // ROWS_PER_LAUNCH)]
        fused = len(final_rows)
        r23_launch = int(record.get("r23", {}).get("launch_count", 0))
        decode = r23_launch - fused
        row_meta = {
            "rep": rep,
            "faphase_rows": len(rows),
            "rows_counted_per_launch": ROWS_PER_LAUNCH,
            "fused_launch_count": fused,
            "r23_launch_count": r23_launch,
            "decode_path_launch_count_derived": decode,
            "logsumexp_launch_count_source": EXPECTED_LOGSUMEXP,
            "logsumexp_count_provenance": "banked R6 route; R35 has no profiler",
            "m_chunks": record.get("m_chunks"),
            "wall_ms": record.get("wall_ms"),
            "gate": record.get("gate"),
            "shape": record.get("shape"),
        }
        metadata.append(row_meta)
        if fused != EXPECTED_FUSED or decode != EXPECTED_DECODE or not record.get("gate", {}).get("pass"):
            structure_pass = False
        row_meta["final_launch_rows"] = final_rows
    (root / "results").mkdir(parents=True, exist_ok=True)
    (root / "results/pass-metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    if not structure_pass or len(records) != 3:
        failure = {"status": "R35_GATE_FAIL", "canary_pass": canary_pass, "structure_pass": structure_pass, "records_present": sorted(records), "pass_metadata": metadata, "shares_banked": False}
        (root / "results/phase-summary.json").write_text(json.dumps(failure, indent=2, sort_keys=True) + "\n")
        print("R35-GATE-FAIL", json.dumps(failure, sort_keys=True))
        return 2
    final_rows = [row for rep in range(3) for row in metadata[rep]["final_launch_rows"]]

    def shares(row):
        total = sum(row)
        return [100 * value / total for value in row] if total else [0.0] * 10

    final_shares = [shares(row) for row in final_rows]
    median_columns = [statistics.median(row[index] for row in final_shares) for index in range(10)]
    per_rep = []
    for rep in range(3):
        group = [shares(row) for row in metadata[rep]["final_launch_rows"]]
        per_rep.append({"rep": rep, "median_column_shares_percent": [statistics.median(row[index] for row in group) for index in range(10)]})
    classes = {"QK_pipeline": [1, 3, 4, 5], "PV_accumulation": [6, 7], "staging_finalize": [0, 2, 8, 9]}
    class_medians = {name: statistics.median(sum(row[index] for index in indices) for row in final_shares) for name, indices in classes.items()}
    movements = [median_columns[index] - bank for index, bank in enumerate(FBANK)]
    named = [{"column": index, "phase": NAMES[index], "movement_points": movements[index]} for index in range(10) if abs(movements[index]) > 10]
    single = [{"column": index, "phase": NAMES[index], "share_percent": median_columns[index]} for index in range(10) if median_columns[index] >= 40]
    class_targets = [{"class": name, "share_percent": value} for name, value in class_medians.items() if value >= 40]
    target = "QK_PIPELINE" if not single and not class_targets else (single[0]["phase"] if single else class_targets[0]["class"])
    arm_env = (root / "results/arm.env").read_text()
    driver_lines = (root / "logs/driver.log").read_text(errors="replace").splitlines()
    resolved = next((line for line in driver_lines if line.startswith("R35-RESOLVED COMMAND ")), "")
    summary = {
        "status": "R35_UNPROFILED_IN_MODEL_SUMMARY",
        "scope": {"aggregation": "aggregate across workgroups", "cycles": "cycles_not_wall", "share_rows": "last FAPHASE row per 128-row launch group", "profiler": "absent", "shape": "GRADED_IN_MODEL_CAUSAL"},
        "canary": {"absolute_column": 136, "all_rows_zero": canary_pass, "faphase_rows_checked": len(all_rows)},
        "wheel_pin_status": "SELF_ADMISSION_PASS",
        "resolved_command": resolved,
        "rocprofv3_absent": "rocprofv3" not in resolved,
        "arm_elapsed": arm_env,
        "pass_metadata": metadata,
        "median_column_shares_percent": dict(zip(NAMES, median_columns)),
        "per_rep_median_column_shares_percent": per_rep,
        "class_median_shares_percent": class_medians,
        "fbank_comparison": {"bank": "evidence/fbank-1218/report.md", "bank_columns_percent": FBANK, "movement_points": movements, "named_findings_over_10_points": named},
        "single_column_at_or_above_40_percent": single,
        "classes_at_or_above_40_percent": class_targets,
        "target": target,
        "price_basis_ms": "18.057157-19.055149",
        "price_status": "TARGET_ONLY_NO_SAVING_FROM_CYCLES",
    }
    (root / "results/phase-summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    for row in metadata:
        printable = {key: value for key, value in row.items() if key != "final_launch_rows"}
        print("R35-PASS-META", json.dumps(printable, sort_keys=True))
    print("R35-CANARY", json.dumps(summary["canary"], sort_keys=True))
    print("R35-CLASS-MEDIAN-SHARES", json.dumps(class_medians, sort_keys=True))
    print("R35-NAMED-FINDINGS", json.dumps(named, sort_keys=True))
    print("R35-TARGET", target)
    print("R35-WHEEL-PIN-STATUS", summary["wheel_pin_status"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
