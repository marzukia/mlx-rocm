#!/usr/bin/env python3
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path("/tmp/r116-record-consolidation")
BASE = ROOT / "evidence/p13-1218/r168-pr-partition"
TRACE = BASE / "traces/profiled/node-a/2558677_kernel_trace.csv"
LOG = BASE / "logs/profiled.log"
RAW = BASE / "results/profiled.json"
rows = list(csv.DictReader(TRACE.open()))
raw = json.loads(RAW.read_text())
for row in rows:
    row["s"] = int(row["Start_Timestamp"])
    row["e"] = int(row["End_Timestamp"])
    row["ns"] = max(0, row["e"] - row["s"])
rows.sort(key=lambda r: r["s"])

decisions = []
for line in LOG.open(errors="replace"):
    match = re.search(r"\[gemm-decide\] M=(\d+) N=(\d+) K=(\d+)", line)
    if match:
        decisions.append(tuple(map(int, match.groups())))
cijk = [r for r in rows if r["Kernel_Name"].startswith("Cijk_")]
assert len(decisions) == len(cijk), (len(decisions), len(cijk))
by_dispatch = {r["Dispatch_Id"]: d for r, d in zip(cijk, decisions)}
steady = [r for r in raw["reps"] if not r.get("cold")]
assert len(steady) == 9

# The profiler fields are global thread counts. qmv_wide uses
# wgrid=((N+7)/8,M), wblock=(32,8), so N=Grid_X/4 and M=Grid_Y/8.
qmv_labels = ["qkv", "o", "gate_up", "down", "qkv", "o", "gate_up", "down"]
qmv_shapes = {
    "qkv": (5120, 3072),
    "o": (3072, 3072),
    "gate_up": (16384, 3072),
    "down": (3072, 8192),
}
qmv_groups = defaultdict(
    lambda: {"count": 0, "ns": 0, "weight_bytes": 0, "logical_bytes": 0, "flops": 0}
)
qmv_rep_rows = []
for rec in steady:
    selected = [r for r in rows if rec["start_ns"] <= r["s"] <= rec["end_ns"]]
    qmv = sorted(
        (r for r in selected if "qmv_wide_kernel" in r["Kernel_Name"]),
        key=lambda r: r["s"],
    )
    assert len(qmv) == 256, (rec["rep"], len(qmv))
    for i, row in enumerate(qmv):
        label = qmv_labels[i % 8]
        n, k = qmv_shapes[label]
        assert int(row["Grid_Size_X"]) // 4 == n, (rec["rep"], i, row["Grid_Size_X"], n)
        assert int(row["Grid_Size_Y"]) // 8 == 1
        ns = row["ns"]
        weight = n * k  # q8: one byte per logical weight
        # Logical kernel traffic: packed weights, per-output-column BF16
        # activation, BF16 scales+biases (two arrays, 64 weights/group),
        # and BF16 output. L2 reuse is not assumed away in this bound.
        logical = weight + n * (2 * k) + (n * k // 16) + (2 * n)
        flops = 2 * n * k
        g = qmv_groups[label]
        g["count"] += 1
        g["ns"] += ns
        g["weight_bytes"] += weight
        g["logical_bytes"] += logical
        g["flops"] += flops
        qmv_rep_rows.append(
            {
                "rep": rec["rep"],
                "index": i,
                "label": label,
                "N": n,
                "K": k,
                "ns": ns,
                "weight_bytes": weight,
                "logical_bytes": logical,
                "flops": flops,
            }
        )

cijk_groups = defaultdict(
    lambda: {
        "count": 0,
        "ns": 0,
        "full_weight_bytes": 0,
        "packed_weight_bytes": 0,
        "activation_bytes": 0,
        "output_bytes": 0,
        "flops": 0,
    }
)
cijk_rep_rows = []
for rec in steady:
    selected = [r for r in rows if rec["start_ns"] <= r["s"] <= rec["end_ns"]]
    for row in selected:
        if not row["Kernel_Name"].startswith("Cijk_"):
            continue
        m, n, k = by_dispatch[row["Dispatch_Id"]]
        ns = row["ns"]
        full_weight = 2 * m * k
        packed_weight = m * k
        activation = 2 * n * k
        output = 2 * m * n
        flops = 2 * m * n * k
        g = cijk_groups[(m, n, k)]
        g["count"] += 1
        g["ns"] += ns
        g["full_weight_bytes"] += full_weight
        g["packed_weight_bytes"] += packed_weight
        g["activation_bytes"] += activation
        g["output_bytes"] += output
        g["flops"] += flops
        cijk_rep_rows.append(
            {
                "rep": rec["rep"],
                "dispatch": row["Dispatch_Id"],
                "M": m,
                "N": n,
                "K": k,
                "ns": ns,
                "full_weight_bytes": full_weight,
                "packed_weight_bytes": packed_weight,
                "activation_bytes": activation,
                "output_bytes": output,
                "flops": flops,
            }
        )

# gemv_single is the f32 lm_head path. Profiler global X is
# ceil(N/16)*32 and Y=16; M=1 and N=200064, K=3072 from the tracked model.
gemv_groups = defaultdict(
    lambda: {
        "count": 0,
        "ns": 0,
        "full_weight_bytes": 0,
        "packed_weight_bytes": 0,
        "activation_bytes": 0,
        "output_bytes": 0,
        "flops": 0,
    }
)
gemv_rep_rows = []
dequant_groups = defaultdict(
    lambda: {
        "count": 0,
        "ns": 0,
        "packed_weight_bytes": 0,
        "full_output_bytes": 0,
        "logical_bytes": 0,
        "flops": 0,
    }
)
dequant_rep_rows = []
for rec in steady:
    selected = [r for r in rows if rec["start_ns"] <= r["s"] <= rec["end_ns"]]
    for row in selected:
        if "gemv_single" not in row["Kernel_Name"]:
            continue
        assert int(row["Grid_Size_X"]) == 400128
        assert int(row["Grid_Size_Y"]) == 16
        n, k, m = 200064, 3072, 1
        ns = row["ns"]
        full_weight = 4 * n * k  # f32 lm_head materialization
        packed_weight = n * k  # counterfactual q8 packed weight
        activation = 4 * k  # f32 activation, one vector
        output = 4 * n  # f32 output
        flops = 2 * m * n * k
        g = gemv_groups[(m, n, k)]
        g["count"] += 1
        g["ns"] += ns
        g["full_weight_bytes"] += full_weight
        g["packed_weight_bytes"] += packed_weight
        g["activation_bytes"] += activation
        g["output_bytes"] += output
        g["flops"] += flops
        gemv_rep_rows.append(
            {
                "rep": rec["rep"],
                "dispatch": row["Dispatch_Id"],
                "M": m,
                "N": n,
                "K": k,
                "ns": ns,
                "full_weight_bytes": full_weight,
                "packed_weight_bytes": packed_weight,
                "activation_bytes": activation,
                "output_bytes": output,
                "flops": flops,
            }
        )
    for row in selected:
        if "affine_dequantize_packed_kernel" not in row["Kernel_Name"]:
            continue
        # q8 pack_factor=1: the profiler global X is the packed element
        # count rounded up to the 256-thread block. The kernel writes BF16.
        packed = int(row["Grid_Size_X"])
        ns = row["ns"]
        full_output = 2 * packed
        logical = packed + full_output + packed // 16
        g = dequant_groups["packed_dequantizer"]
        g["count"] += 1
        g["ns"] += ns
        g["packed_weight_bytes"] += packed
        g["full_output_bytes"] += full_output
        g["logical_bytes"] += logical
        dequant_rep_rows.append(
            {
                "rep": rec["rep"],
                "dispatch": row["Dispatch_Id"],
                "ns": ns,
                "packed_weight_bytes": packed,
                "full_output_bytes": full_output,
                "logical_bytes": logical,
            }
        )


def rate(group, byte_key):
    seconds = group["ns"] / 1e9
    return {
        "launches": group["count"],
        "ms_total": group["ns"] / 1e6,
        "bytes_total": group[byte_key],
        "bytes_per_pass": group[byte_key] / 9,
        "GB_per_s": group[byte_key] / seconds / 1e9,
        "flops_per_s": group["flops"] / seconds,
    }


result = {
    "source": {
        "trace": "evidence/p13-1218/r168-pr-partition/traces/profiled/node-a/2558677_kernel_trace.csv",
        "log": "evidence/p13-1218/r168-pr-partition/logs/profiled.log",
        "raw": "evidence/p13-1218/r168-pr-partition/results/profiled.json",
        "steady_reps": 9,
        "profiler_interpretation": "Grid fields are global thread counts; qmv N=Grid_X/4 and M=Grid_Y/8; gemv N=(Grid_X/32)*16 and M=1.",
    },
    "qmv": {label: rate(g, "weight_bytes") for label, g in qmv_groups.items()},
    "qmv_logical": {label: rate(g, "logical_bytes") for label, g in qmv_groups.items()},
    "cijk": {
        str(shape): rate(g, "packed_weight_bytes") for shape, g in cijk_groups.items()
    },
    "gemv": {
        str(shape): rate(g, "packed_weight_bytes") for shape, g in gemv_groups.items()
    },
    "dequant": rate(dequant_groups["packed_dequantizer"], "packed_weight_bytes"),
    "rows": {
        "qmv": len(qmv_rep_rows),
        "cijk": len(cijk_rep_rows),
        "gemv": len(gemv_rep_rows),
        "dequant": len(dequant_rep_rows),
    },
}
# Counterfactual: every matrix launch uses the corresponding qmv pooled
# weight-only rate. The lm_head uses the pooled qmv rate as an explicit
# no-bias packed-kernel proxy, not as an available route.
all_groups = (
    list(qmv_groups.values())
    + list(cijk_groups.values())
    + list(gemv_groups.values())
    + list(dequant_groups.values())
)
weight_total = sum(
    g["packed_weight_bytes"] if "packed_weight_bytes" in g else g["weight_bytes"]
    for g in all_groups
)
ns_total = sum(g["ns"] for g in qmv_groups.values())
weight_rate = (
    sum(g["weight_bytes"] for g in qmv_groups.values()) / (ns_total / 1e9) / 1e9
)
current_full_weight_total = (
    sum(g["full_weight_bytes"] for g in cijk_groups.values())
    + sum(g["weight_bytes"] for g in qmv_groups.values())
    + sum(g["full_weight_bytes"] for g in gemv_groups.values())
    + sum(g["full_output_bytes"] for g in dequant_groups.values())
)
result["counterfactual_weight_only"] = {
    "packed_weight_bytes_total": weight_total,
    "packed_weight_bytes_per_pass": weight_total / 9,
    "current_full_weight_bytes_total": current_full_weight_total,
    "current_full_weight_bytes_per_pass": current_full_weight_total / 9,
    "pooled_qmv_weight_GB_per_s": weight_rate,
    "projected_ms_per_pass": (weight_total / 9) / weight_rate / 1e9 * 1000,
    "assumption": "Each logical weight is read once per launch at q8; activation, scales, biases, output, L2 reuse, and dequant staging are excluded. The lm_head uses the pooled qmv rate as a no-bias proxy.",
}
logical_total = sum(g["logical_bytes"] for g in qmv_groups.values())
# For the non-qmv rows use the same qmv logical-traffic formula, with the
# appropriate output width for the current f32 lm_head only in the current
# traffic column; the counterfactual uses BF16 output for every row.
for g in cijk_groups.values():
    m, n, k = next(key for key, value in cijk_groups.items() if value is g)
    logical_total += g["count"] * (
        g["packed_weight_bytes"] / g["count"]
        + n * (2 * k)
        + (g["packed_weight_bytes"] / g["count"]) // 16
        + 2 * n
    )
for g in gemv_groups.values():
    m, n, k = next(key for key, value in gemv_groups.items() if value is g)
    logical_total += g["count"] * (
        g["packed_weight_bytes"] / g["count"]
        + n * (2 * k)
        + (g["packed_weight_bytes"] / g["count"]) // 16
        + 2 * n
    )
logical_total += sum(g["logical_bytes"] for g in dequant_groups.values())
qmv_logical_rate = (
    sum(g["logical_bytes"] for g in qmv_groups.values()) / (ns_total / 1e9) / 1e9
)
result["counterfactual_logical"] = {
    "logical_bytes_total": logical_total,
    "logical_bytes_per_pass": logical_total / 9,
    "pooled_qmv_logical_GB_per_s": qmv_logical_rate,
    "projected_ms_per_pass_at_qmv_logical_rate": (logical_total / 9)
    / qmv_logical_rate
    / 1e9
    * 1000,
    "projected_ms_per_pass_at_weight_rate": (logical_total / 9)
    / weight_rate
    / 1e9
    * 1000,
    "assumption": "Packed q8 weights plus per-output-column BF16 activation, BF16 scales+biases, and BF16 output for every matrix launch. The logical-rate column assumes L2 reuse; the weight-rate column holds bandwidth at the measured packed-weight rate. The lm_head uses the pooled qmv rate as a no-bias proxy.",
}
import hashlib
import statistics


def rep_median(rows, key):
    values = defaultdict(list)
    for row in rows:
        values[row["rep"]].append(row[key])
    return statistics.median(sum(v) for v in values.values())


baseline = {
    "cijk_median_ms": rep_median(cijk_rep_rows, "ns") / 1e6,
    "qmv_median_ms": rep_median(qmv_rep_rows, "ns") / 1e6,
    "gemv_median_ms": rep_median(gemv_rep_rows, "ns") / 1e6,
    "dequant_median_ms": rep_median(dequant_rep_rows, "ns") / 1e6,
}
baseline["exact_row_sum_ms"] = (
    baseline["cijk_median_ms"]
    + baseline["qmv_median_ms"]
    + baseline["gemv_median_ms"]
    + baseline["dequant_median_ms"]
)
baseline["cloudy_published_rounded_ms"] = 89.8212
baseline["rounding_difference_ms"] = baseline["exact_row_sum_ms"] - 89.8212
result["baseline"] = baseline

source_text = (ROOT / "mlx/backend/rocm/quantized/qmm.hip").read_text()
entries = []
for match in re.finditer(
    r"\{(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(true|false)\}",
    source_text,
):
    values = match.groups()
    entries.append(tuple(map(int, values[:6])) + (values[6] == "true",))
choice_results = []
for n, k, bits in [
    (5120, 3072, 8),
    (16384, 3072, 8),
    (3072, 3072, 8),
    (3072, 8192, 8),
    (200064, 3072, 8),
]:
    matching = [e for e in entries if e[1] == n and e[2] == k and e[3] == bits]
    for m in (512, 977, 978):
        if not matching:
            choice_results.append(
                {"N": n, "K": k, "bits": bits, "M": m, "selection": "WMMA_MAP_MISS"}
            )
            continue
        best = min(matching, key=lambda e: abs(e[0] - m))
        distance = abs(best[0] - m)
        choice_results.append(
            {
                "N": n,
                "K": k,
                "bits": bits,
                "M": m,
                "nearest_M": best[0],
                "distance": distance,
                "map_wmma": best[6],
                "selection": "WMMA" if best[6] or distance > 128 else "DEQUANT",
            }
        )
result["choice_map"] = choice_results
result["source_hashes"] = {
    name: hashlib.md5(path.read_bytes()).hexdigest()
    for name, path in [("trace", TRACE), ("log", LOG), ("raw", RAW)]
}
print(json.dumps(result, indent=2, sort_keys=True))
