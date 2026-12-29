#!/usr/bin/env python3
"""Check R20 split-key launcher geometry before exactness or wall runs."""

import argparse
import json
import re
from pathlib import Path


def number(text, key):
    match = re.search(rf"\b{re.escape(key)}=(\d+)", text)
    return int(match.group(1)) if match else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--control-log", required=True)
    parser.add_argument("--candidate-log", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split-count", type=int, required=True)
    parser.add_argument("--expected-workgroups", type=int, required=True)
    args = parser.parse_args()
    result = {}
    for label, path in (
        ("control", args.control_log),
        ("candidate", args.candidate_log),
    ):
        text = Path(path).read_text(errors="replace")
        layout_lines = [
            line
            for line in text.splitlines()
            if "[wmma-layout]" in line and "global_scratch_bytes=" in line
        ]
        occupancy_lines = [
            line
            for line in text.splitlines()
            if "[wmma-layout]" in line and "blocks_per_CU=" in line
        ]
        route_lines = [
            line for line in text.splitlines() if "[attention-split-key]" in line
        ]
        layout = layout_lines[-1] if layout_lines else ""
        occupancy = occupancy_lines[-1] if occupancy_lines else ""
        route = route_lines[-1] if route_lines else ""
        row = {
            "dynamic_smem": number(layout, "dynamic_smem"),
            "blocks_per_cu": number(occupancy, "blocks_per_CU"),
            "grid_bm": number(layout, "grid_bm"),
            "grid_workgroups": number(layout, "grid_workgroups"),
            "global_scratch_bytes": number(layout, "global_scratch_bytes"),
            "m128_value": number(layout, "m128_value"),
            "split_count": number(route, "split_count"),
            "route_workgroups": number(route, "grid_workgroups"),
            "route_dynamic_smem": number(route, "dynamic_smem"),
            "route_present": bool(route_lines),
        }
        if label == "candidate":
            row["pass"] = (
                row["dynamic_smem"] is not None
                and row["dynamic_smem"] <= 16384
                and row["blocks_per_cu"] == 4
                and row["grid_bm"] == 64
                and row["grid_workgroups"] == args.expected_workgroups
                and row["global_scratch_bytes"] == args.expected_workgroups * 16384
                and row["m128_value"] == 0
                and row["route_present"]
                and row["split_count"] == args.split_count
                and row["route_workgroups"] == args.expected_workgroups
                and row["route_dynamic_smem"] == row["dynamic_smem"]
            )
        else:
            row["pass"] = (
                row["dynamic_smem"] == 16384
                and row["blocks_per_cu"] == 4
                and row["grid_bm"] == 64
                and row["grid_workgroups"] == 384
                and row["global_scratch_bytes"] == 384 * 16384
                and row["m128_value"] == 0
                and not row["route_present"]
            )
        result[label] = row
    Path(args.output).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))
    return 0 if all(row["pass"] for row in result.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
