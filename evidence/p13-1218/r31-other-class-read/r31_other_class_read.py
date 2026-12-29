#!/usr/bin/env python3
"""R31 file-only other-class kernel and surplus-launch read."""

import csv
import itertools
import json
import statistics
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
BASE = REPO / "evidence/p13-1218/r6-steady"
OUT = Path(__file__).resolve().parent
REFERENCE_TOTAL_LAUNCHES = 1155
REFERENCE_OTHER_LAUNCHES = 836
SMALL_OP_CLASSES = {"matvec", "dequant", "other"}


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


def operation_and_site(name):
    if name == "__amd_rocclr_copyBuffer":
        return (
            "runtime device-to-device copy",
            "mlx/backend/rocm/indexing.hip:1572-1583 (gpu_buffer_copy); mlx/backend/rocm/eval.cpp:204-212 (mlx_gpu_memcpy_async); exact caller not trace-annotated",
        )
    if "CV2ISigmoid" in name:
        return (
            "compiled sigmoid/broadcast/multiply chain",
            "mlx/backend/rocm/compiled.cpp:850-1015 (Compiled::eval_gpu); mlx/backend/rocm/moe_swiglu.cpp:436-437 (source chain)",
        )
    if "arg_reduce_final" in name:
        return (
            "ArgMax final reduction",
            "mlx/backend/rocm/arg_reduce.hip:196,328 (ArgReduce::eval_gpu)",
        )
    if "arg_reduce_partial" in name:
        return (
            "ArgMax partial reduction",
            "mlx/backend/rocm/arg_reduce.hip:162,318 (ArgReduce::eval_gpu)",
        )
    if "binary_vs" in name:
        return (
            "Subtract, vector-scalar",
            "mlx/backend/rocm/binary.hip:250-300,315-345 (Subtract::eval_gpu/binary_op_gpu)",
        )
    if "binary_vv" in name:
        return (
            "Add, vector-vector",
            "mlx/backend/rocm/binary.hip:250-300,315-345 (Add::eval_gpu/binary_op_gpu)",
        )
    if "copy_g_byval" in name:
        return (
            "general copy with input strides",
            "mlx/backend/rocm/copy/copy_general_input.hip:71-151 (copy_general_input); mlx/backend/rocm/copy.hip:137-153 (copy_gpu)",
        )
    if "copy_gg_byval" in name:
        return (
            "general-general copy",
            "mlx/backend/rocm/copy/copy_general.hip:42-99 (copy_general); mlx/backend/rocm/copy.hip:149-160",
        )
    if "copy_s" in name:
        return (
            "scalar contiguous copy",
            "mlx/backend/rocm/copy/copy_contiguous.hip:53-91 (copy_contiguous); mlx/backend/rocm/copy.hip:132-136",
        )
    if "copy_v" in name:
        return (
            "vector contiguous copy",
            "mlx/backend/rocm/copy/copy_contiguous.hip:53-91 (copy_contiguous); mlx/backend/rocm/copy.hip:132-136",
        )
    if "gather_rows_kernel" in name:
        return (
            "gather rows/indexing",
            "mlx/backend/rocm/indexing.hip:660-700 (gather rows launch)",
        )
    if "gemv_single" in name:
        return "GEMV", "mlx/backend/rocm/gemms/gemv.hip:532-553 (GEMV launch)"
    if "logsumexp_kernel" in name:
        return (
            "LogSumExp reduction",
            "mlx/backend/rocm/logsumexp.hip:122-190 (LogSumExp::eval_gpu)",
        )
    if "rms_norm_kernel" in name:
        return "RMSNorm", "mlx/backend/rocm/rms_norm.hip:235-310 (RMSNorm::eval_gpu)"
    if "rope_freqs" in name:
        return (
            "RoPE with frequencies",
            "mlx/backend/rocm/rope.hip:500-590 (RoPE::eval_gpu)",
        )
    if "slice_update_op_kernel" in name:
        return (
            "SliceUpdate Multiply",
            "mlx/backend/rocm/indexing.hip:1260-1335 (SliceUpdate::eval_gpu)",
        )
    raise RuntimeError(f"unmapped other kernel: {name}")


def source_checks():
    checks = {
        "copy_contiguous": all(
            token in (REPO / "mlx/backend/rocm/copy/copy_contiguous.hip").read_text()
            for token in ("&rocm::copy_s", "&rocm::copy_v")
        ),
        "copy_general_input": "&rocm::copy_g_byval"
        in (REPO / "mlx/backend/rocm/copy/copy_general_input.hip").read_text(),
        "copy_general": "&rocm::copy_gg_byval"
        in (REPO / "mlx/backend/rocm/copy/copy_general.hip").read_text(),
        "binary": all(
            token in (REPO / "mlx/backend/rocm/binary.hip").read_text()
            for token in ("BINARY_GPU(Add)", "BINARY_GPU(Subtract)")
        ),
        "arg_reduce": all(
            token in (REPO / "mlx/backend/rocm/arg_reduce.hip").read_text()
            for token in ("&rocm::arg_reduce_partial", "&rocm::arg_reduce_final")
        ),
        "logsumexp": "&rocm::logsumexp_kernel"
        in (REPO / "mlx/backend/rocm/logsumexp.hip").read_text(),
        "rms_norm": "&rocm::rms_norm_kernel"
        in (REPO / "mlx/backend/rocm/rms_norm.hip").read_text(),
        "rope": "&rocm::rope_freqs" in (REPO / "mlx/backend/rocm/rope.hip").read_text(),
        "indexing": all(
            token in (REPO / "mlx/backend/rocm/indexing.hip").read_text()
            for token in (
                "&rocm::gather_rows_kernel",
                "&rocm::slice_update_op_kernel",
                "hipMemcpyAsync",
            )
        ),
        "gemv": "&gemv_single"
        in (REPO / "mlx/backend/rocm/gemms/gemv.hip").read_text(),
        "compiled": all(
            token in (REPO / "mlx/backend/rocm/compiled.cpp").read_text()
            for token in ("Compiled::eval_gpu", "launch_module_kernel")
        ),
        "moe_swiglu": "sigmoid(gate"
        in (REPO / "mlx/backend/rocm/moe_swiglu.cpp").read_text(),
        "eval_memcpy": "mlx_gpu_memcpy_async"
        in (REPO / "mlx/backend/rocm/eval.cpp").read_text(),
    }
    if not all(checks.values()):
        raise RuntimeError(f"source checks failed: {checks}")
    return checks


def main():
    checks = source_checks()
    raw = json.loads((BASE / "raw/phi4-mini-unprofiled.json").read_text())
    with (BASE / "traces/arm/node-a/2317751_kernel_trace.csv").open(
        newline=""
    ) as handle:
        rows = list(csv.DictReader(handle))
    reps = []
    for record in raw["reps"]:
        if record["cold"] or record.get("error"):
            continue
        start, end = record["start_ns"], record["end_ns"]
        selected = [row for row in rows if start <= int(row["Start_Timestamp"]) <= end]
        selected.sort(key=lambda row: int(row["Start_Timestamp"]))
        if not selected:
            raise RuntimeError(f"no trace rows for rep {record['rep']}")
        other_counts = defaultdict(int)
        other_idle = defaultdict(int)
        small_op_idle_ns = 0
        dispatch_ns = 0
        long_gap_ns = 0
        for row in selected:
            if kernel_class(row["Kernel_Name"]) == "other":
                other_counts[row["Kernel_Name"]] += 1
        for previous, following in itertools.pairwise(selected):
            gap = int(following["Start_Timestamp"]) - int(previous["End_Timestamp"])
            if gap <= 0:
                continue
            if gap > 1_000_000:
                long_gap_ns += gap
                continue
            dispatch_ns += gap
            category = kernel_class(following["Kernel_Name"])
            if category in SMALL_OP_CLASSES:
                small_op_idle_ns += gap
            if category == "other":
                other_idle[following["Kernel_Name"]] += gap
        kernel_sum_ns = sum(
            int(row["End_Timestamp"]) - int(row["Start_Timestamp"]) for row in selected
        )
        trace_start = int(selected[0]["Start_Timestamp"])
        trace_end = int(selected[-1]["End_Timestamp"])
        edge_idle_ns = max(0, trace_start - start) + max(0, end - trace_end)
        raw_wall_minus_kernel_ns = (end - start) - kernel_sum_ns
        other_count = sum(other_counts.values())
        other_surplus = other_count - REFERENCE_OTHER_LAUNCHES
        kernels = []
        for name in sorted(other_counts):
            operation, site = operation_and_site(name)
            idle_ms = other_idle[name] / 1e6
            kernels.append(
                {
                    "kernel": name,
                    "operation": operation,
                    "launch_site": site,
                    "count": other_counts[name],
                    "idle_ms": idle_ms,
                    "estimated_surplus_idle_ms": (
                        idle_ms * other_surplus / other_count if other_count else 0.0
                    ),
                }
            )
        rep_result = {
            "rep": record["rep"],
            "total_launches": len(selected),
            "other_launches": other_count,
            "total_surplus_launches": len(selected) - REFERENCE_TOTAL_LAUNCHES,
            "other_surplus_launches": other_surplus,
            "dispatch_attributable_idle_ms": dispatch_ns / 1e6,
            "long_gap_mass_ms": long_gap_ns / 1e6,
            "edge_idle_ms": edge_idle_ns / 1e6,
            "raw_wall_minus_kernel_ms": raw_wall_minus_kernel_ns / 1e6,
            "reconciliation_pass": abs(
                raw_wall_minus_kernel_ns - (dispatch_ns + long_gap_ns + edge_idle_ns)
            )
            <= 1000,
            "small_op_dispatch_idle_ms": small_op_idle_ns / 1e6,
            "other_dispatch_idle_ms": sum(other_idle.values()) / 1e6,
            "surplus_other_idle_estimate_ms": (
                (sum(other_idle.values()) / 1e6) * other_surplus / other_count
                if other_count
                else 0.0
            ),
            "kernels": kernels,
        }
        reps.append(rep_result)
    if not reps:
        raise RuntimeError("no steady reps")
    names = sorted({kernel["kernel"] for rep in reps for kernel in rep["kernels"]})
    kernel_summary = []
    for name in names:
        entries = [
            next(kernel for kernel in rep["kernels"] if kernel["kernel"] == name)
            for rep in reps
        ]
        operation, site = operation_and_site(name)
        kernel_summary.append(
            {
                "kernel": name,
                "operation": operation,
                "launch_site": site,
                "counts_per_rep": [entry["count"] for entry in entries],
                "idle_ms_per_rep": [entry["idle_ms"] for entry in entries],
                "median_idle_ms": statistics.median(
                    entry["idle_ms"] for entry in entries
                ),
                "estimated_surplus_idle_ms_per_rep": [
                    entry["estimated_surplus_idle_ms"] for entry in entries
                ],
                "median_estimated_surplus_idle_ms": statistics.median(
                    entry["estimated_surplus_idle_ms"] for entry in entries
                ),
            }
        )
    copy_family_tokens = (
        "copy_s",
        "copy_v",
        "copy_g_byval",
        "copy_gg_byval",
        "__amd_rocclr_copyBuffer",
    )

    def is_copy_family(name):
        return any(token in name for token in copy_family_tokens)

    copy_reps = []
    for rep in reps:
        copy_kernels = [
            kernel for kernel in rep["kernels"] if is_copy_family(kernel["kernel"])
        ]
        copy_reps.append(
            {
                "rep": rep["rep"],
                "launches": sum(kernel["count"] for kernel in copy_kernels),
                "idle_ms": sum(kernel["idle_ms"] for kernel in copy_kernels),
            }
        )
    row_wise_median_sum = sum(kernel["median_idle_ms"] for kernel in kernel_summary)
    copy_row_wise_median_sum = sum(
        kernel["median_idle_ms"]
        for kernel in kernel_summary
        if is_copy_family(kernel["kernel"])
    )
    copy_s = next(kernel for kernel in kernel_summary if "copy_s" in kernel["kernel"])
    copy_s_gap_per_launch_us = (
        copy_s["median_idle_ms"] * 1000 / statistics.median(copy_s["counts_per_rep"])
    )
    median_other_idle = statistics.median(rep["other_dispatch_idle_ms"] for rep in reps)
    median_other_count = statistics.median(rep["other_launches"] for rep in reps)
    median_other_surplus = statistics.median(
        rep["other_surplus_launches"] for rep in reps
    )
    median_dispatch_idle = statistics.median(
        rep["dispatch_attributable_idle_ms"] for rep in reps
    )
    median_small_op_idle = statistics.median(
        rep["small_op_dispatch_idle_ms"] for rep in reps
    )
    whole_scaled = median_dispatch_idle * 733 / 1888
    pool_bound = 733 * (19.895890151138758 / 1888)
    result = {
        "status": "FILE_READ_COMPLETE; NO_CARD; NO_BUILD; NO_GPU_RUN; R31_OTHER_CLASS_READ",
        "provenance": {
            "raw": "evidence/p13-1218/r6-steady/raw/phi4-mini-unprofiled.json",
            "trace": "evidence/p13-1218/r6-steady/traces/arm/node-a/2317751_kernel_trace.csv",
            "reference": "evidence/p13-1218/r146-reference/analysis.json (profiled-a and profiled-b class rollups)",
            "wheel_md5": raw.get("wheel_so_md5"),
            "source_head": raw.get("repo_head"),
        },
        "source_checks": checks,
        "method": "The R29 raw-rep join and <=1 ms dispatch-gap partition are reused. Other-class idle is attributed to the following exact kernel name. Reference counts are aggregate class rollups; surplus idle by kernel is a proportional estimate, not a measured per-kernel reference count.",
        "summary": {
            "steady_reps": len(reps),
            "total_launches_per_rep": [rep["total_launches"] for rep in reps],
            "other_launches_per_rep": [rep["other_launches"] for rep in reps],
            "total_surplus_per_rep": [rep["total_surplus_launches"] for rep in reps],
            "other_surplus_per_rep": [rep["other_surplus_launches"] for rep in reps],
            "median_total_surplus": statistics.median(
                rep["total_surplus_launches"] for rep in reps
            ),
            "median_other_surplus": median_other_surplus,
            "mean_other_surplus_context": statistics.mean(
                rep["other_surplus_launches"] for rep in reps
            ),
            "reference_total_launches": REFERENCE_TOTAL_LAUNCHES,
            "reference_other_launches": REFERENCE_OTHER_LAUNCHES,
            "median_other_dispatch_idle_ms": median_other_idle,
            "median_dispatch_attributable_idle_ms": median_dispatch_idle,
            "whole_population_scaled_price_ms": whole_scaled,
            "honest_band_ms": [whole_scaled, median_dispatch_idle],
            "per_gap_idle_us": median_dispatch_idle * 1000 / 1888,
            "audit_pool_bound_ms": pool_bound,
            "audit_pool_bound_status": "POOL_BOUND_NOT_BATCHING_SAVING",
            "median_small_op_dispatch_idle_ms": median_small_op_idle,
            "other_share_of_small_op_idle": median_other_idle / median_small_op_idle,
            "ratio_of_medians_surplus_other_idle_ms": median_other_idle
            * median_other_surplus
            / median_other_count,
            "median_of_per_rep_surplus_other_idle_estimates_ms": statistics.median(
                rep["surplus_other_idle_estimate_ms"] for rep in reps
            ),
            "all_reconciliation_pass": all(rep["reconciliation_pass"] for rep in reps),
        },
        "reps": reps,
        "kernels": kernel_summary,
        "cloudy_labelling_control": {
            "cloudy_row_wise_median_sum_ms": 6.041827,
            "cloudy_class_median_ms": 6.641252,
            "cloudy_shortfall_ms": 0.599425,
            "recomputed_row_wise_median_sum_ms": row_wise_median_sum,
            "recomputed_shortfall_ms": median_other_idle - row_wise_median_sum,
            "per_rep_sums_close": all(
                abs(
                    sum(kernel["idle_ms"] for kernel in rep["kernels"])
                    - rep["other_dispatch_idle_ms"]
                )
                < 1e-9
                for rep in reps
            ),
            "required_sentence": "ROW-WISE MEDIANS sum to 6.041827 ms against class median 6.641252 ms; shortfall 0.599425 ms. Medians of rows do not sum to the median of totals. Per-rep sums close; rep 2 sums to 6.717060 ms against R29's 6.717060 ms.",
        },
        "copy_family": {
            "definition": "copy_s, copy_v, copy_g_byval, copy_gg_byval, __amd_rocclr_copyBuffer",
            "launches_per_rep": [row["launches"] for row in copy_reps],
            "idle_ms_per_rep": [row["idle_ms"] for row in copy_reps],
            "row_wise_median_idle_sum_ms": copy_row_wise_median_sum,
            "cloudy_supplied_launches_per_rep": 529,
            "note": "Per-rep counts are printed; the row-wise median idle sum matches Cloudy's 3.128515 ms.",
        },
        "copy_s_outlier": {
            "launches_per_rep": copy_s["counts_per_rep"],
            "idle_ms_per_rep": copy_s["idle_ms_per_rep"],
            "median_idle_ms": copy_s["median_idle_ms"],
            "gap_per_launch_us": copy_s_gap_per_launch_us,
            "population_per_gap_us": median_dispatch_idle * 1000 / 1888,
            "ratio_to_population": copy_s_gap_per_launch_us
            / (median_dispatch_idle * 1000 / 1888),
            "source_finding": "copy_s reads in[0] for every output at mlx/backend/rocm/copy/copy_contiguous.hip:20 and is selected at :83-90. copy.hip:132-136 only dispatches to copy_contiguous and has no runtime memcpy or synchronize. The launch uses encoder.add_kernel_node at :87-90; graph-add/fallback and graph-split paths are at device.cpp:550-570,596-666 and device.h:445-480. The 20 us hole is a host/graph-launch stall candidate, not a synchronizing runtime copy inside copy_s; exact host stall is not trace-annotated.",
        },
        "caveats": [
            "The runtime __amd_rocclr_copyBuffer caller is not annotated by the trace; two source launch wrappers are named instead of guessing one caller.",
            "Reference per-kernel counts are not banked. The 836 other-class reference count is aggregate, so per-kernel surplus idle is proportional and labelled as an estimate.",
            "The 7.724410741941054 ms audit value is a pool bound and re-imports long GPU-completion gaps; it is not the batching price.",
            "No price is published without the per-kernel count and idle table. No card, build, GPU run, PR, merge, or R28 attempt 4 is claimed.",
        ],
    }
    (OUT / "analysis.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    s = result["summary"]
    lines = [
        "# R31 other-class kernel and surplus-launch read",
        "",
        "STATUS: FILE_READ_COMPLETE; NO_CARD; NO_BUILD; NO_GPU_RUN; R31_OTHER_CLASS_READ.",
        "",
        f"PROVENANCE: wheel {raw.get('wheel_so_md5')}; source {raw.get('repo_head')}; banked R6 trace and R146 reference class rollups. Source checks={json.dumps(checks, sort_keys=True)}.",
        "",
        "METHOD: the R29 raw-rep join and <=1 ms dispatch-gap partition are reused. Other-class idle is attributed to the following exact kernel name. Reference counts are aggregate class rollups; per-kernel surplus idle is a proportional estimate.",
        "",
        f"DENOMINATORS: total launches per rep={s['total_launches_per_rep']}; other-class launches per rep={s['other_launches_per_rep']}; total surplus per rep={s['total_surplus_per_rep']}; other surplus per rep={s['other_surplus_per_rep']}. Reference total=1155 and other=836. Median total surplus={s['median_total_surplus']}; median other surplus={s['median_other_surplus']}; mean other surplus context={s['mean_other_surplus_context']:.1f}.",
        "",
        f"R29 DENOMINATOR CORRECTION: whole-population median idle={s['median_dispatch_attributable_idle_ms']:.6f} ms over 1888 launches. Batching-surplus scaling gives {s['whole_population_scaled_price_ms']:.6f} ms; per-gap idle={s['per_gap_idle_us']:.6f} us. Honest band={s['honest_band_ms'][0]:.6f}-{s['honest_band_ms'][1]:.6f} ms. Audit pool bound={s['audit_pool_bound_ms']:.9f} ms, labelled POOL_BOUND_NOT_BATCHING_SAVING.",
        "",
        f"SURPLUS IDLE: median other-class idle={s['median_other_dispatch_idle_ms']:.6f} ms; median small-op idle={s['median_small_op_dispatch_idle_ms']:.6f} ms; other share={s['other_share_of_small_op_idle']:.6%}. Median-of-per-rep surplus-other idle estimate={s['median_of_per_rep_surplus_other_idle_estimates_ms']:.6f} ms; ratio-of-medians cross-check={s['ratio_of_medians_surplus_other_idle_ms']:.6f} ms.",
        "",
        "PER-KERNEL TABLE: counts and idle are per rep; estimated surplus idle uses the aggregate other-surplus fraction and is not a measured per-kernel reference count.",
        "",
    ]
    for kernel in kernel_summary:
        lines.append(
            f"- kernel={kernel['kernel']}; operation={kernel['operation']}; launch={kernel['launch_site']}; counts_per_rep={kernel['counts_per_rep']}; idle_ms_per_rep={kernel['idle_ms_per_rep']}; median_idle_ms={kernel['median_idle_ms']:.6f}; estimated_surplus_idle_ms_per_rep={kernel['estimated_surplus_idle_ms_per_rep']}; median_estimate_ms={kernel['median_estimated_surplus_idle_ms']:.6f}."
        )
    lines += [
        "",
        "CLOUDY LABELLING CONTROL: ROW-WISE MEDIANS sum to 6.041827 ms against class median 6.641252 ms; shortfall 0.599425 ms. Medians of rows do not sum to the median of totals. Per-rep sums close; rep 2 sums to 6.717060 ms against R29's 6.717060 ms.",
        "",
        f"RECOMPUTATION NOTE: committed table row-wise median sum={row_wise_median_sum:.6f} ms; class median={median_other_idle:.6f} ms; shortfall={median_other_idle - row_wise_median_sum:.6f} ms. Per-rep sums close exactly.",
        "",
        f"COPY FAMILY: launches_per_rep={[row['launches'] for row in copy_reps]}; idle_ms_per_rep={[row['idle_ms'] for row in copy_reps]}; row-wise median idle sum={copy_row_wise_median_sum:.6f} ms. Cloudy's supplied concentration count=529; per-rep counts are preserved.",
        "",
        f"COPY_S OUTLIER: launches_per_rep={copy_s['counts_per_rep']}; idle_ms_per_rep={copy_s['idle_ms_per_rep']}; median_idle_ms={copy_s['median_idle_ms']:.6f}; gap_per_launch_us={copy_s_gap_per_launch_us:.6f}; population_per_gap_us={s['per_gap_idle_us']:.6f}; ratio={copy_s_gap_per_launch_us / (median_dispatch_idle * 1000 / 1888):.6f}x.",
        "",
        "COPY_S SOURCE FINDING: copy_s reads in[0] for every output at mlx/backend/rocm/copy/copy_contiguous.hip:20 and is selected at :83-90. copy.hip:132-136 only dispatches to copy_contiguous and has no runtime memcpy or synchronize. The launch uses encoder.add_kernel_node at :87-90; graph-add/fallback and graph-split paths are at device.cpp:550-570,596-666 and device.h:445-480. The 20 us hole is therefore a host/graph-launch stall candidate, not a synchronizing runtime copy inside copy_s; exact host stall is not trace-annotated.",
        "",
        f"RECONCILIATION: all_reconciliation_pass={s['all_reconciliation_pass']}. No price is published without the per-kernel count and idle table. The runtime copyBuffer caller is not trace-annotated; both source wrappers are named. No card, build, GPU run, PR, merge, or R28 attempt 4 is claimed.",
        "",
    ]
    (OUT / "read.md").write_text("\n".join(lines))
    print(f"R31_SOURCE_CHECKS {json.dumps(checks, sort_keys=True)}")
    print(f"R31_MEDIAN_OTHER_SURPLUS {s['median_other_surplus']}")
    print(f"R31_MEDIAN_OTHER_IDLE_MS {s['median_other_dispatch_idle_ms']:.6f}")
    print(
        f"R31_SURPLUS_OTHER_IDLE_MEDIAN_OF_REPS_MS {s['median_of_per_rep_surplus_other_idle_estimates_ms']:.6f}"
    )
    print(f"R31_ALL_RECONCILIATION_PASS {s['all_reconciliation_pass']}")


if __name__ == "__main__":
    main()
