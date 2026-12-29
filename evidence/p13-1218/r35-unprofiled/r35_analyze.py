#!/usr/bin/env python3
"""Validate and summarize the R35 unprofiled in-model arm.

The arm log can interleave stdout diagnostics with FAPHASE printf output.  The
analyzer keeps the physical-line census, recovers shape labels only when the
adjacent rows agree, and publishes partial-rep shares without hiding a failed
self-gate.  FA_PROFILE shares are rankings, not wall prices.
"""

import json
import re
import statistics
import sys
from collections import defaultdict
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
ROWS_PER_LAUNCH = 128
EXPECTED_FUSED = 31
EXPECTED_DECODE = 64
EXPECTED_LOGSUMEXP = 2
NUMBER = re.compile(r"[-+]?(?:\d+\.\d+|\d+)(?:[eE][-+]?\d+)?")
SHAPE = re.compile(r"FAPHASE D=(\d+) qL=(\d+) kL=(\d+):\s*(.*)$")
DIAGNOSTIC_MARKERS = (
    "[gemm-decide]",
    "[gemm-pipe]",
    "[wmma-layout]",
    "[rescale-batch]",
    "[pin-debug]",
)


def parse_values(text):
    # A concurrent diagnostic can be inserted before the remaining FAPHASE
    # values.  Do not consume its M/N/K/dt/batch numbers as phase values.
    for marker in DIAGNOSTIC_MARKERS:
        text = text.split(marker, 1)[0]
    values = [float(value) for value in NUMBER.findall(text)]
    return values if len(values) == 10 else None


def read_records(lines):
    records = []
    current_rep = None
    for line_number, line in enumerate(lines, 1):
        start = re.match(r"^R35-REP-START rep=(\d+)$", line)
        if start:
            current_rep = int(start.group(1))
            continue
        if re.match(r"^R35-REP-END rep=\d+", line):
            current_rep = None
            continue
        if "FAPHASE" not in line:
            continue
        match = SHAPE.search(line)
        shape = tuple(int(value) for value in match.group(1, 2, 3)) if match else None
        values = parse_values(match.group(4)) if match else None
        records.append(
            {
                "line": line_number,
                "rep": current_rep,
                "shape": shape,
                "explicit_shape": shape,
                "values": values,
                "shape_inferred": False,
            }
        )

    # Cloudy's correction: never infer a shape on a parse failure.  The
    # unclassified rows remain visible in the census and abort the gate.
    return records


def shape_name(shape):
    if shape is None:
        return "UNCLASSIFIED"
    return "D=%d/qL=%d/kL=%d" % shape  # noqa: UP031


def shape_census(records, use_inferred=True):
    census = defaultdict(
        lambda: {"faphase_rows": 0, "parseable_rows": 0, "shape_inferred_rows": 0}
    )
    for record in records:
        shape = record["shape"] if use_inferred else record["explicit_shape"]
        key = shape_name(shape)
        entry = census[key]
        entry["faphase_rows"] += 1
        entry["parseable_rows"] += int(record["values"] is not None)
        entry["shape_inferred_rows"] += int(bool(record["shape_inferred"]))
    result = []
    for key in sorted(census):
        entry = census[key]
        entry["shape"] = key
        entry["launch_groups"] = entry["faphase_rows"] // ROWS_PER_LAUNCH
        entry["partial_group_rows"] = entry["faphase_rows"] % ROWS_PER_LAUNCH
        result.append(entry)
    return result


def shares(values):
    total = sum(values)
    if total <= 0:
        return None
    return [100.0 * value / total for value in values]


def median_shares(rows):
    if not rows:
        return None
    return {
        name: statistics.median(row[index] for row in rows)
        for index, name in enumerate(NAMES)
    }


def summarize_shape(rows, record):
    rows = sorted(rows, key=lambda row: row["line"])
    final_records = [
        rows[index + ROWS_PER_LAUNCH - 1]
        for index in range(0, len(rows) - ROWS_PER_LAUNCH + 1, ROWS_PER_LAUNCH)
    ]
    final_values = [row["values"] for row in final_records if row["values"] is not None]
    share_rows = [shares(values) for values in final_values]
    share_rows = [row for row in share_rows if row is not None]
    basis = "last physical row of each complete 128-row launch group"
    if not share_rows:
        share_rows = [
            shares(row["values"]) for row in rows if row["values"] is not None
        ]
        share_rows = [row for row in share_rows if row is not None]
        basis = "all parseable rows; no complete final row was parseable"
    parse_failures = sum(row["values"] is None for row in rows)
    nonzero = [
        row["line"]
        for row in rows
        if row["values"] is not None and row["values"][8] != 0.0
    ]
    median = median_shares(share_rows)
    accounted = sum(median.values()) if median else 0.0
    launch_total_shares = []
    for index in range(0, len(rows) - ROWS_PER_LAUNCH + 1, ROWS_PER_LAUNCH):
        group = rows[index : index + ROWS_PER_LAUNCH]
        totals = [
            sum(row["values"][column] for row in group if row["values"] is not None)
            for column in range(len(NAMES))
        ]
        launch_share = shares(totals)
        if launch_share is not None:
            launch_total_shares.append(launch_share)
    summing_median = median_shares(launch_total_shares)
    parseable_count = sum(row["values"] is not None for row in rows)
    return {
        "shape": shape_name(rows[0]["shape"]),
        "faphase_rows": len(rows),
        "rows_counted_per_launch": ROWS_PER_LAUNCH,
        "parseable_rows": parseable_count,
        "parse_failures": parse_failures,
        "shape_inferred_rows": sum(row["shape_inferred"] for row in rows),
        "launch_groups": len(rows) // ROWS_PER_LAUNCH,
        "partial_group_rows": len(rows) % ROWS_PER_LAUNCH,
        "fused_launch_count": len(rows) // ROWS_PER_LAUNCH,
        "decode_path_launch_count": EXPECTED_DECODE,
        "decode_path_count_provenance": "banked R6 route; R23 counter is residual-only",
        "logsumexp_launch_count": EXPECTED_LOGSUMEXP,
        "logsumexp_count_provenance": "banked R6 route; R35 has no profiler",
        "share_row_basis": basis,
        "share_rows_used": len(share_rows),
        "median_column_shares_percent": median,
        "independent_median_shares": {
            "label": "independent medians, do not sum to 100%",
            "column_median_sum_percent": accounted,
            "median_sum_gap_percent": 100.0 - accounted,
            "gap_cause": "INDEPENDENT_MEDIANS_STATISTIC_PROPERTY_NOT_LOST_ROWS",
        },
        "summing_table": {
            "label": "per-launch totals; median of whole-row shares",
            "launch_groups_with_parseable_rows": len(launch_total_shares),
            "per_launch_total_shares_percent": launch_total_shares,
            "median_whole_row_shares_percent": summing_median,
            "independent_median_shares_percent": median,
        },
        "row_coverage": {
            "parseable_rows": parseable_count,
            "total_rows": len(rows),
            "accounted_percent": 100.0 * parseable_count / len(rows) if rows else 0.0,
            "residual_rows": parse_failures,
            "residual_percent": 100.0 * parse_failures / len(rows) if rows else 0.0,
        },
        "nonzero_parseable_rows": nonzero,
        "wall_ms": record.get("wall_ms"),
        "gate": record.get("gate"),
        "final_launch_rows": [
            row["values"] for row in final_records if row["values"] is not None
        ],
    }


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: r35_analyze.py SESSION_DIR")
    root = Path(sys.argv[1])
    lines = (root / "logs/arm.log").read_text(errors="replace").splitlines()
    records = read_records(lines)
    parseable = [
        row for row in records if row["values"] is not None and row["shape"] is not None
    ]
    nonzero = [row["line"] for row in parseable if row["values"][8] != 0.0]
    parse_abort = any(row["values"] is None or row["shape"] is None for row in records)
    canary_pass = (
        bool(records)
        and not parse_abort
        and len(parseable) == len(records)
        and not nonzero
    )

    result_records = {}
    for rep in range(3):
        path = root / f"raw/rep-{rep}/result.json"
        if path.exists():
            result_records[rep] = json.loads(path.read_text())

    per_rep = []
    for rep, record in sorted(result_records.items()):
        rep_rows = [row for row in records if row["rep"] == rep]
        by_shape = defaultdict(list)
        for row in rep_rows:
            if row["shape"] is not None:
                by_shape[row["shape"]].append(row)
        shape_summaries = [
            summarize_shape(rows, record)
            for _, rows in sorted(
                by_shape.items(), key=lambda item: shape_name(item[0])
            )
        ]
        per_rep.append(
            {
                "rep": rep,
                "record_present": True,
                "unclassified_rows": sum(row["shape"] is None for row in rep_rows),
                "wall_ms": record.get("wall_ms"),
                "gate": record.get("gate"),
                "r23_residual_launch_count": record.get("r23", {}).get(
                    "launch_count", 0
                ),
                "shape_classes": shape_summaries,
            }
        )

    complete_arm = len(result_records) == 3
    arm_gate_pass = bool(result_records) and all(
        record.get("gate", {}).get("pass") is True for record in result_records.values()
    )
    structure_pass = not parse_abort and canary_pass and complete_arm and arm_gate_pass
    for rep in range(3):
        rep_summary = next((item for item in per_rep if item["rep"] == rep), None)
        if rep_summary is None or not rep_summary["shape_classes"]:
            structure_pass = False
            continue
        for shape in rep_summary["shape_classes"]:
            if shape["fused_launch_count"] != EXPECTED_FUSED or not shape["gate"].get(
                "pass"
            ):
                structure_pass = False

    gate_status = (
        "R35_GATE_PASS"
        if complete_arm and arm_gate_pass and structure_pass
        else "R35_GATE_FAIL"
    )
    summary = {
        "status": "R35_PARSE_ABORT" if parse_abort else "INSTRUMENT_INFLATED_STATE",
        "parse_abort": parse_abort,
        "parse_defect": (
            "TRUNCATED_OR_INTERLEAVED_FAPHASE_LINES" if parse_abort else "NONE"
        ),
        "gate_status": gate_status,
        "phase_mix_status": "RANKING_ONLY_NOT_PRICE",
        "n": len(result_records),
        "n_reps_with_records": len(result_records),
        "n_reps_with_parseable_rows": sum(
            any(shape["median_column_shares_percent"] for shape in rep["shape_classes"])
            for rep in per_rep
        ),
        "records_present": sorted(result_records),
        "scope": {
            "aggregation": "aggregate across workgroups",
            "cycles": "cycles_not_wall",
            "profiler": "absent",
            "shape": "GRADED_IN_MODEL_CAUSAL",
            "physical_line_census": "each line containing FAPHASE is one census record",
            "shape_inference": "DISABLED; any parse failure aborts the gate",
        },
        "canary": {
            "absolute_column": 136,
            "all_rows_zero": canary_pass,
            "parseable_rows_all_zero": not nonzero,
            "verification": (
                "PARSE_ABORT"
                if parse_abort
                else ("COMPLETE" if canary_pass else "INCOMPLETE_OR_FAILED")
            ),
            "faphase_rows_checked": len(records),
            "parse_failures": len(records) - len(parseable),
            "parseable_rows": len(parseable),
            "nonzero_parseable_rows": nonzero,
        },
        "raw_explicit_shape_census": shape_census(records, use_inferred=False),
        "shape_census": shape_census(records, use_inferred=False),
        "pass_metadata": per_rep,
        "price_basis_ms": "27.502-28.500 graded attention class; context only",
        "price_status": "NOT_PRICED; FA_PROFILE shares are a ranking, never a wall price",
    }
    results = root / "results"
    results.mkdir(parents=True, exist_ok=True)
    (results / "phase-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    (results / "pass-metadata.json").write_text(
        json.dumps(per_rep, indent=2, sort_keys=True) + "\n"
    )

    arm_env = root / "results/arm.env"
    if arm_env.exists():
        summary["arm_env"] = arm_env.read_text()
    driver = root / "logs/driver.log"
    if driver.exists():
        driver_lines = driver.read_text(errors="replace").splitlines()
        resolved = next(
            (line for line in driver_lines if line.startswith("R35-RESOLVED COMMAND ")),
            "",
        )
        summary["resolved_command"] = resolved
        summary["rocprofv3_absent"] = "rocprofv3" not in resolved
        (results / "phase-summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n"
        )

    print(
        "R35-STATUS",
        json.dumps(
            {
                "status": summary["status"],
                "gate_status": gate_status,
                "n": summary["n"],
                "phase_mix_status": summary["phase_mix_status"],
            },
            sort_keys=True,
        ),
    )
    if parse_abort:
        print(
            "R35-PARSE-ABORT",
            json.dumps(
                {
                    "status": summary["status"],
                    "parse_defect": summary["parse_defect"],
                    "parse_failures": summary["canary"]["parse_failures"],
                    "shape_inferred_rows": 0,
                },
                sort_keys=True,
            ),
        )
    print("R35-CANARY", json.dumps(summary["canary"], sort_keys=True))
    print("R35-SHAPE-CENSUS", json.dumps(summary["shape_census"], sort_keys=True))
    for rep in per_rep:
        for shape in rep["shape_classes"]:
            printable = {
                key: value
                for key, value in shape.items()
                if key not in {"final_launch_rows", "summing_table"}
            }
            printable["rep"] = rep["rep"]
            print("R35-SHAPE-SHARES", json.dumps(printable, sort_keys=True))
            if shape.get("summing_table"):
                summing = dict(shape["summing_table"])
                summing["rep"] = rep["rep"]
                summing["shape"] = shape["shape"]
                print("R35-SUMMING-TABLE", json.dumps(summing, sort_keys=True))
    print(
        "R35-GATE",
        json.dumps(
            {
                "status": gate_status,
                "complete_arm": complete_arm,
                "arm_gate_pass": arm_gate_pass,
                "structure_pass": structure_pass,
                "records_present": sorted(result_records),
            },
            sort_keys=True,
        ),
    )
    return 0 if gate_status == "R35_GATE_PASS" and structure_pass else 2


if __name__ == "__main__":
    sys.exit(main())
