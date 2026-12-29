#!/usr/bin/env python3
"""Build the R14 window-content gate and per-kernel arm table."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def kernel_class(name):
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
        for row in payload.get("reps", [])
        if not row.get("cold") and not row.get("error")
    ]


def aggregate(payload):
    rows = steady(payload)
    classes = defaultdict(lambda: {"launches": 0, "duration_ms": 0.0})
    kernels = defaultdict(lambda: {"launches": 0, "duration_ms": 0.0})
    for rep in rows:
        for name, value in (rep.get("kernel_classes") or {}).items():
            classes[name]["launches"] += value.get("launches", 0)
            classes[name]["duration_ms"] += value.get("duration_ms", 0.0)
        for row in rep.get("kernel_rollup") or []:
            key = (row["kernel_name"], row["grid_shape"])
            kernels[key]["launches"] += row.get("launches", 0)
            kernels[key]["duration_ms"] += row.get("duration_ms", 0.0)
    count = len(rows)
    divisor = count if count else 1
    return count, classes, kernels, divisor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--control", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--table", required=True)
    args = parser.parse_args()
    control = json.loads(Path(args.control).read_text())
    candidate = json.loads(Path(args.candidate).read_text())
    cc, cp, ck, cd = aggregate(control)
    ac, ap, ak, ad = aggregate(candidate)
    table = []
    for key in sorted(set(ck) | set(ak)):
        left = ck.get(key, {"launches": 0, "duration_ms": 0.0})
        right = ak.get(key, {"launches": 0, "duration_ms": 0.0})
        table.append(
            {
                "kernel_name": key[0],
                "grid_shape": key[1],
                "class": kernel_class(key[0]),
                "control_launches": left["launches"],
                "candidate_launches": right["launches"],
                "control_ms": left["duration_ms"],
                "candidate_ms": right["duration_ms"],
                "launch_delta": right["launches"] - left["launches"],
                "duration_delta_ms": right["duration_ms"] - left["duration_ms"],
            }
        )
    differences = []
    for name in sorted(set(cp) | set(ap)):
        left = cp.get(name, {"launches": 0, "duration_ms": 0.0})
        right = ap.get(name, {"launches": 0, "duration_ms": 0.0})
        control_mean = left["launches"] / cd
        candidate_mean = right["launches"] / ad
        difference = candidate_mean - control_mean
        if abs(difference) > 2:
            differences.append(
                {
                    "class": name,
                    "control_mean_launches": control_mean,
                    "candidate_mean_launches": candidate_mean,
                    "delta": difference,
                }
            )
    attention_control = cp.get("attention", {"duration_ms": 0.0})["duration_ms"] / cd
    attention_candidate = ap.get("attention", {"duration_ms": 0.0})["duration_ms"] / ad
    gate_pass = cc > 0 and ac > 0 and not differences
    if cc == 0 or ac == 0:
        status = "UNJUDGED_NO_STEADY_REPS"
    elif not gate_pass:
        status = "REJECTED_RERUN_REQUIRED"
    elif attention_candidate <= 20:
        status = "PASS"
    else:
        status = "BUILT_NEGATIVE"
    result = {
        "method": "steady per-rep class aggregation from banked profiler analysis; class gate compares mean launches per rep",
        "control_steady_reps": cc,
        "candidate_steady_reps": ac,
        "window_content_gate_pass": gate_pass,
        "window_equal": "WINDOW_EQUAL" if gate_pass else "WINDOW_UNEQUAL",
        "class_launch_differences_over_2": differences,
        "attention_control_ms": attention_control,
        "attention_candidate_ms": attention_candidate,
        "attention_bar_ms": 20.0,
        "class_leg_status": status,
        "max_one_rerun": True,
    }
    Path(args.output).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    Path(args.table).write_text(json.dumps(table, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "window_content_gate_pass",
                    "window_equal",
                    "class_launch_differences_over_2",
                    "attention_candidate_ms",
                    "class_leg_status",
                )
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
