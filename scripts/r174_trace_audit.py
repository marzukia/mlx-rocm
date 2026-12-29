#!/usr/bin/env python3
"""Parse rocprofv3 CSVs by the Kernel_Name header and audit route presence."""

import argparse
import csv
import json
import sys
from pathlib import Path


def audit_trace(path):
    stats = {}
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "Kernel_Name" not in reader.fieldnames:
            raise ValueError(f"Kernel_Name header missing in {path}")
        for row in reader:
            name = row.get("Kernel_Name") or ""
            if "affine_dequantize_packed_kernel" in name:
                key = "affine_dequantize_packed_kernel"
            elif "qmv_wide_kernel" in name:
                key = "qmv_wide_kernel"
            elif "qmm_wmma" in name:
                key = "qmm_wmma"
            else:
                continue
            item = stats.setdefault(
                key,
                {
                    "launches": 0,
                    "duration_ms": 0.0,
                    "grid_x": set(),
                    "resource_tuples": set(),
                },
            )
            item["launches"] += 1
            item["duration_ms"] += (
                int(row["End_Timestamp"]) - int(row["Start_Timestamp"])
            ) / 1e6
            item["grid_x"].add(row.get("Grid_Size_X", ""))
            item["resource_tuples"].add(
                (
                    row.get("LDS_Block_Size", ""),
                    row.get("Scratch_Size", ""),
                    row.get("VGPR_Count", ""),
                    row.get("Accum_VGPR_Count", ""),
                    row.get("SGPR_Count", ""),
                )
            )
    for item in stats.values():
        item["grid_x"] = sorted(item["grid_x"])
        item["resource_tuples"] = sorted(item["resource_tuples"])
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    result = {
        "method": "CSV DictReader by Kernel_Name header; duration=(End_Timestamp-Start_Timestamp)/1e6 ms; no last-column parsing",
        "root": str(root),
        "arms": {},
    }
    for arm in ("control", "candidate"):
        files = sorted((root / "traces" / arm).rglob("*kernel_trace.csv"))
        if not files:
            raise SystemExit(f"no kernel traces under {root}/traces/{arm}")
        kernels = {}
        for path in files:
            for name, values in audit_trace(path).items():
                target = kernels.setdefault(
                    name,
                    {
                        "launches": 0,
                        "duration_ms": 0.0,
                        "grid_x": set(),
                        "resource_tuples": set(),
                    },
                )
                target["launches"] += values["launches"]
                target["duration_ms"] += values["duration_ms"]
                target["grid_x"].update(values["grid_x"])
                target["resource_tuples"].update(values["resource_tuples"])
        for item in kernels.values():
            item["grid_x"] = sorted(item["grid_x"])
            item["resource_tuples"] = sorted(item["resource_tuples"])
        result["arms"][arm] = {
            "trace_files": [str(path) for path in files],
            "kernels": kernels,
            "qmm_wmma_launches": kernels.get("qmm_wmma", {}).get("launches", 0),
        }
    result["route_verdict"] = (
        "FUSED_WMMA_PROVEN"
        if all(arm["qmm_wmma_launches"] > 0 for arm in result["arms"].values())
        else "SHIPPED_WMMA_ABSENT"
    )
    output = Path(args.output)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {"output": str(output), "route_verdict": result["route_verdict"]},
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    sys.exit(main())
