#!/usr/bin/env python3
"""Apply the R18 profiled-pair window and WMMA premise gates."""

import argparse
import json
import re
import statistics
from collections import defaultdict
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


def steady(payload):
    return [
        row
        for rep in payload.get("reps", [])
        if not rep.get("cold") and not rep.get("error")
        for row in [rep]
    ]


def class_totals(payload):
    rows = steady(payload)
    totals = []
    for rep in rows:
        source = rep.get("kernel_classes") or {}
        classes = {
            "attention": dict(source.get("attention") or {}),
            "matrix": {
                "launches": (source.get("dense_gemm") or {}).get("launches", 0)
                + (source.get("matvec") or {}).get("launches", 0),
                "duration_ms": (source.get("dense_gemm") or {}).get("duration_ms", 0.0)
                + (source.get("matvec") or {}).get("duration_ms", 0.0),
            },
            "other": {
                "launches": (source.get("dequant") or {}).get("launches", 0)
                + (source.get("other") or {}).get("launches", 0),
                "duration_ms": (source.get("dequant") or {}).get("duration_ms", 0.0)
                + (source.get("other") or {}).get("duration_ms", 0.0),
            },
        }
        totals.append(classes)
    count = len(totals)
    means = {}
    for category in ("attention", "matrix", "other"):
        means[category] = {
            "launches": (
                statistics.mean(row[category]["launches"] for row in totals)
                if count
                else None
            ),
            "duration_ms": (
                statistics.mean(row[category]["duration_ms"] for row in totals)
                if count
                else None
            ),
        }
    return count, means


def kernel_totals(payload):
    result = defaultdict(lambda: {"launches": 0, "duration_ms": 0.0})
    for rep in steady(payload):
        for row in rep.get("kernel_rollup", []):
            key = (row.get("kernel_name", ""), row.get("grid_shape", ""))
            result[key]["launches"] += row.get("launches", 0)
            result[key]["duration_ms"] += row.get("duration_ms", 0.0)
    return result


def wmma_rows(payload):
    return [
        row
        for rep in steady(payload)
        for row in rep.get("kernel_rollup", [])
        if "kernel_sdpa_flash_wmma" in row.get("kernel_name", "")
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--control", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--candidate-log", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--table", required=True)
    args = parser.parse_args()
    control = json.loads(Path(args.control).read_text())
    candidate = json.loads(Path(args.candidate).read_text())
    cc, cp = class_totals(control)
    ac, ap = class_totals(candidate)
    differences = []
    for category in ("matrix", "other"):
        left = cp[category]["launches"]
        right = ap[category]["launches"]
        delta = None if left is None or right is None else right - left
        if delta is not None and abs(delta) > 2:
            differences.append(
                {
                    "class": category,
                    "control_mean_launches": left,
                    "candidate_mean_launches": right,
                    "delta": delta,
                }
            )
    log_text = Path(args.candidate_log).read_text(errors="replace")
    expected_match = re.search(r"expected_wmma_launches_per_rep=(\d+)", log_text)
    expected_workgroups_match = re.search(r"expected_wmma_workgroups=(\d+)", log_text)
    expected_launches = int(expected_match.group(1)) if expected_match else None
    expected_workgroups = (
        int(expected_workgroups_match.group(1)) if expected_workgroups_match else None
    )
    cw = wmma_rows(control)
    aw = wmma_rows(candidate)
    measured_control = statistics.mean(row["launches"] for row in cw) if cw else None
    measured_candidate = statistics.mean(row["launches"] for row in aw) if aw else None
    grids = sorted({row.get("grid_shape", "") for row in aw})
    wmma_pass = (
        expected_launches is not None
        and measured_candidate is not None
        and measured_candidate == expected_launches
    )
    attention_control = cp["attention"]["duration_ms"]
    attention_candidate = ap["attention"]["duration_ms"]
    window_pass = cc > 0 and ac > 0 and not differences
    if cc == 0 or ac == 0:
        status = "UNJUDGED_NO_STEADY_REPS"
    elif not window_pass:
        status = "REJECTED_RERUN_REQUIRED"
    elif not wmma_pass:
        status = "PREMISE_FALSE_WMMA_COUNT"
    elif attention_candidate is None or attention_candidate > 20:
        status = "BUILT_NEGATIVE"
    else:
        status = "PASS"
    result = {
        "method": "steady per-rep kernel rollups; two-launch tolerance applies only to matrix and other; WMMA expectation comes from the candidate launcher print",
        "control_steady_reps": cc,
        "candidate_steady_reps": ac,
        "window_content_gate_pass": window_pass,
        "window_equal": "WINDOW_EQUAL" if window_pass else "WINDOW_UNEQUAL",
        "untouched_class_differences_over_2": differences,
        "attention_control_ms": attention_control,
        "attention_candidate_ms": attention_candidate,
        "attention_bar_ms": 20.0,
        "attention_leg_pass": attention_candidate is not None
        and attention_candidate <= 20,
        "expected_wmma_launches_per_rep": expected_launches,
        "measured_control_wmma_launches_per_rep": measured_control,
        "measured_candidate_wmma_launches_per_rep": measured_candidate,
        "expected_wmma_workgroups": expected_workgroups,
        "measured_candidate_wmma_grids": grids,
        "wmma_expectation_pass": wmma_pass,
        "class_leg_status": status,
        "max_one_rerun": True,
    }
    Path(args.output).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    left = kernel_totals(control)
    right = kernel_totals(candidate)
    table = []
    for key in sorted(set(left) | set(right)):
        a = left.get(key, {"launches": 0, "duration_ms": 0.0})
        b = right.get(key, {"launches": 0, "duration_ms": 0.0})
        table.append(
            {
                "kernel_name": key[0],
                "grid_shape": key[1],
                "class": class_for(key[0]),
                "untouched_class": class_for(key[0]) in ("matrix", "other"),
                "control_launches": a["launches"],
                "candidate_launches": b["launches"],
                "control_ms": a["duration_ms"],
                "candidate_ms": b["duration_ms"],
                "launch_delta": b["launches"] - a["launches"],
                "duration_delta_ms": b["duration_ms"] - a["duration_ms"],
            }
        )
    Path(args.table).write_text(json.dumps(table, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "window_equal",
                    "untouched_class_differences_over_2",
                    "attention_candidate_ms",
                    "expected_wmma_launches_per_rep",
                    "measured_candidate_wmma_launches_per_rep",
                    "wmma_expectation_pass",
                    "class_leg_status",
                )
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
