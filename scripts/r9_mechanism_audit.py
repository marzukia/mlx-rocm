#!/usr/bin/env python3
"""Compare R9 control/candidate per-rep kernel rollups and occupancy evidence."""

import argparse
import json
import statistics
from pathlib import Path


def class_for(name):
    lowered = name.lower()
    if any(token in lowered for token in ("sdpa", "attention", "flash", "logsumexp")):
        return "attention"
    if any(
        token in lowered
        for token in (
            "cijk",
            "qmm",
            "qmv",
            "gemm",
            "matmul",
            "gemv",
            "rocblas",
            "ggml",
            "mul_mat",
        )
    ):
        return "matrix"
    return "other"


def steady_rows(payload):
    return [
        row
        for row in payload.get("reps", [])
        if not row.get("cold") and not row.get("error")
    ]


def aggregate(payload):
    result = {}
    for rep in steady_rows(payload):
        for row in rep.get("kernel_rollup", []):
            key = (row["kernel_name"], row["grid_shape"])
            item = result.setdefault(key, {"launches": 0, "duration_ms": 0.0})
            item["launches"] += row["launches"]
            item["duration_ms"] += row["duration_ms"]
    return result


def layout_lines(path):
    if not path:
        return []
    return [
        line
        for line in Path(path).read_text(errors="replace").splitlines()
        if "[wmma-layout]" in line or "blocks_per_CU=" in line
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--control", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--control-log")
    parser.add_argument("--candidate-log")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    control = json.loads(Path(args.control).read_text())
    candidate = json.loads(Path(args.candidate).read_text())
    left = aggregate(control)
    right = aggregate(candidate)
    rows = []
    for key in sorted(set(left) | set(right)):
        a = left.get(key, {"launches": 0, "duration_ms": 0.0})
        b = right.get(key, {"launches": 0, "duration_ms": 0.0})
        ratio = b["duration_ms"] / a["duration_ms"] if a["duration_ms"] else None
        movement = abs(ratio - 1.0) if ratio is not None else None
        rows.append(
            {
                "kernel_name": key[0],
                "grid_shape": key[1],
                "class": class_for(key[0]),
                "untouched_class": class_for(key[0]) == "other",
                "control_launches": a["launches"],
                "candidate_launches": b["launches"],
                "control_ms": a["duration_ms"],
                "candidate_ms": b["duration_ms"],
                "duration_ratio": ratio,
                "movement_ratio": movement,
                "contaminated": movement is not None and movement > 0.03,
            }
        )
    attention = []
    for label, payload in (("control", control), ("candidate", candidate)):
        values = [
            rep["kernel_classes"].get("attention", {}) for rep in steady_rows(payload)
        ]
        attention.append(
            {
                "arm": label,
                "steady_reps": len(values),
                "mean_attention_ms": (
                    statistics.mean(row.get("duration_ms", 0.0) for row in values)
                    if values
                    else None
                ),
                "mean_attention_launches": (
                    statistics.mean(row.get("launches", 0) for row in values)
                    if values
                    else None
                ),
                "per_rep": values,
            }
        )
    candidate_attention = attention[1]["mean_attention_ms"]
    candidate_layout = layout_lines(args.candidate_log)
    blocks = [line for line in candidate_layout if "blocks_per_CU=" in line]
    occupancy = None
    if blocks:
        try:
            occupancy = int(blocks[-1].split("blocks_per_CU=")[1].split()[0])
        except (ValueError, IndexError):
            occupancy = None
    if candidate_attention is None:
        read = "NO_STEADY_REPS"
    elif candidate_attention >= 26:
        read = "MEMBER_DEAD_ON_SPEED"
    elif candidate_attention <= 20 and occupancy == 4:
        read = "STRUCTURE_WINS"
    elif 20 < candidate_attention < 26 and occupancy == 2:
        read = "MIXED_TILE_OCCUPANCY"
    else:
        read = "MIXED_OTHER"
    payload = {
        "method": "steady per-rep kernel rollups; movement_ratio > 0.03 is contamination; occupancy comes from launcher prints",
        "attention": attention,
        "candidate_occupancy_blocks_per_cu": occupancy,
        "candidate_layout_lines": candidate_layout,
        "control_layout_lines": layout_lines(args.control_log),
        "contamination_rows": rows,
        "untouched_contamination_rows": [
            row for row in rows if row["untouched_class"] and row["contaminated"]
        ],
        "pre_registered_read": read,
    }
    Path(args.output).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "output": args.output,
                "pre_registered_read": read,
                "candidate_occupancy_blocks_per_cu": occupancy,
                "untouched_contamination_rows": len(
                    payload["untouched_contamination_rows"]
                ),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
