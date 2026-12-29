#!/usr/bin/env python3
"""Assign profiled kernel classes to each in-process R6 repetition."""

import argparse
import csv
import json
import sys
from pathlib import Path


def kernel_class(name):
    lowered = name.lower()
    if "affine_dequantize_packed_kernel" in name:
        return "dequant"
    if "cijk" in lowered:
        return "dense_gemm"
    if "qmv_wide_kernel" in name:
        return "matvec"
    if any(
        token in lowered
        for token in (
            "kernel_sdpav_1pass",
            "kernel_sdpa_flash_wmma",
            "flash_attention",
            "attention",
        )
    ):
        return "attention"
    return "other"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True)
    parser.add_argument("--trace", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    payload = json.loads(Path(args.raw).read_text())
    trace_files = sorted(Path(args.trace).rglob("*kernel_trace.csv"))
    if not trace_files:
        raise SystemExit(f"no kernel traces under {args.trace}")
    rows = []
    for path in trace_files:
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or "Kernel_Name" not in reader.fieldnames:
                raise ValueError(f"Kernel_Name header missing in {path}")
            rows.extend(reader)
    result = {
        "method": "per-rep monotonic start_ns/end_ns intervals joined to CSV Start_Timestamp; Kernel_Name header used for classes",
        "source_raw": args.raw,
        "trace_files": [str(path) for path in trace_files],
        "reps": [],
    }
    for record in payload.get("reps", []):
        if "start_ns" not in record or "end_ns" not in record:
            raise ValueError("rep lacks start_ns/end_ns")
        selected = [
            row
            for row in rows
            if record["start_ns"] <= int(row["Start_Timestamp"]) <= record["end_ns"]
        ]
        classes = {}
        kernels = {}
        for row in selected:
            name = row.get("Kernel_Name") or ""
            category = kernel_class(name)
            item = classes.setdefault(category, {"launches": 0, "duration_ms": 0.0})
            item["launches"] += 1
            duration = (int(row["End_Timestamp"]) - int(row["Start_Timestamp"])) / 1e6
            item["duration_ms"] += duration
            grid = " ".join(row.get("Grid_Size_" + axis, "") for axis in "XYZ")
            key = (name, grid)
            kernel = kernels.setdefault(key, {"launches": 0, "duration_ms": 0.0})
            kernel["launches"] += 1
            kernel["duration_ms"] += duration
        result["reps"].append(
            {
                "rep": record.get("rep"),
                "cold": record.get("cold"),
                "error": record.get("error"),
                "wall_ms": record.get("wall_ms"),
                "hits": record.get("hits"),
                "inserts": record.get("inserts"),
                "evictions": record.get("evictions"),
                "trace_rows": len(selected),
                "total_kernel_ms": sum(
                    (int(row["End_Timestamp"]) - int(row["Start_Timestamp"])) / 1e6
                    for row in selected
                ),
                "kernel_classes": classes,
                "kernel_rollup": [
                    {
                        "kernel_name": name,
                        "grid_shape": grid,
                        "launches": value["launches"],
                        "duration_ms": value["duration_ms"],
                    }
                    for (name, grid), value in sorted(kernels.items())
                ],
            }
        )
    steady = [row for row in result["reps"] if not row["cold"] and not row["error"]]
    dequant = [
        row["kernel_classes"].get("dequant", {}).get("launches", 0) for row in steady
    ]
    if not steady:
        read = "NO_STEADY_REPS"
    elif all(value == 0 for value in dequant):
        read = "PACKED_READ_CAPACITY_NOT_GRADED_SPEED"
    elif all(value >= 120 for value in dequant):
        read = "CACHE_NOT_WARM_FILL_ON_GRADED_WALL"
    else:
        read = "MIXED_STEADY_DEQUANT"
    result["pre_registered_read"] = read
    result["steady_dequant_launches"] = dequant
    output = Path(args.output)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    for row in result["reps"]:
        print("R6-REP " + json.dumps(row, sort_keys=True))
    print(
        "R6-READ "
        + json.dumps(
            {"verdict": read, "steady_dequant_launches": dequant}, sort_keys=True
        )
    )


if __name__ == "__main__":
    sys.exit(main())
