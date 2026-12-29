#!/usr/bin/env python3
import csv
import hashlib
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

FIELDS = [
    "Grid_Size_X",
    "Grid_Size_Y",
    "Grid_Size_Z",
    "Workgroup_Size_X",
    "Workgroup_Size_Y",
    "Workgroup_Size_Z",
    "LDS_Block_Size",
    "Scratch_Size",
    "VGPR_Count",
    "Accum_VGPR_Count",
]


def percentile(values, fraction):
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    position = (len(values) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    weight = position - lower
    return values[lower] * (1 - weight) + values[upper] * weight


def duration_stats(values):
    return {
        "launches": len(values),
        "total_ms": sum(values),
        "min_ms": min(values),
        "p25_ms": percentile(values, 0.25),
        "median_ms": statistics.median(values),
        "mean_ms": statistics.mean(values),
        "p75_ms": percentile(values, 0.75),
        "p90_ms": percentile(values, 0.90),
        "p95_ms": percentile(values, 0.95),
        "max_ms": max(values),
    }


def geometry_record(row):
    geometry = {name: int(row[name]) for name in FIELDS}
    blocks = geometry["Grid_Size_X"] * geometry["Grid_Size_Y"] * geometry["Grid_Size_Z"]
    work_per_block = (
        geometry["Workgroup_Size_X"]
        * geometry["Workgroup_Size_Y"]
        * geometry["Workgroup_Size_Z"]
    )
    geometry["blocks_per_launch"] = blocks
    geometry["work_per_block_threads"] = work_per_block
    geometry["threads_per_launch"] = blocks * work_per_block
    return geometry


def main():
    source = Path(sys.argv[1])
    destination = Path(sys.argv[2])
    grouped = defaultdict(list)
    with source.open(newline="") as handle:
        for row in csv.DictReader(handle):
            name = row["Kernel_Name"]
            if "kernel_sdpa_flash_wmma" in name:
                family = "attention"
            elif name.startswith("Cijk_"):
                family = "dense_cijk"
            else:
                continue
            duration_ms = (
                int(row["End_Timestamp"]) - int(row["Start_Timestamp"])
            ) / 1e6
            grouped[(family, "ALL")].append(duration_ms)
            grouped[(family, tuple(row[name] for name in FIELDS))].append(duration_ms)
    result = {
        "source": str(source),
        "source_md5": hashlib.md5(source.read_bytes()).hexdigest(),
        "duration_units": "milliseconds computed from End_Timestamp minus Start_Timestamp nanoseconds",
        "definitions": {
            "blocks_per_launch": "Grid_Size_X * Grid_Size_Y * Grid_Size_Z",
            "work_per_block_threads": "Workgroup_Size_X * Workgroup_Size_Y * Workgroup_Size_Z",
            "threads_per_launch": "blocks_per_launch * work_per_block_threads",
        },
        "families": {},
    }
    for (family, geometry_key), durations in sorted(
        grouped.items(), key=lambda item: (item[0][0], str(item[0][1]))
    ):
        entry = result["families"].setdefault(family, {"all": None, "geometries": []})
        if geometry_key == "ALL":
            entry["all"] = duration_stats(durations)
            continue
        row = dict(zip(FIELDS, geometry_key))
        geometry = geometry_record(row)
        geometry["duration"] = duration_stats(durations)
        entry["geometries"].append(geometry)
    attention = result["families"]["attention"]["all"]
    attention_geometry = result["families"]["attention"]["geometries"][0]
    current_blocks = attention_geometry["blocks_per_launch"]
    target_blocks = 98304
    scale = target_blocks / current_blocks
    result["prediction"] = {
        "candidate": "double attention Grid_Size_X from 3072 to 6144 while keeping Grid_Size_Y=16 and the 128-thread workgroup",
        "current_blocks_per_launch": current_blocks,
        "target_blocks_per_launch": target_blocks,
        "predicted_attention_launch_total_ms_per_step": attention["total_ms"] / scale,
        "predicted_saving_ms_per_step": attention["total_ms"]
        - attention["total_ms"] / scale,
        "predicted_attention_median_launch_ms": attention_geometry["duration"][
            "median_ms"
        ]
        / scale,
        "basis": "linear block-count scaling of the 310 traced attention launches; this is a hypothesis, not a proven mechanism",
        "falsification": "the block-count prediction is falsified if the next candidate attention launch total differs from the prediction by more than 10 percent",
    }
    destination.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["prediction"], indent=2))


if __name__ == "__main__":
    main()
