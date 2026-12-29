#!/usr/bin/env python3
"""R76 zero-card pricing read from banked R25/R26/R33 artifacts."""

import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

FIX_WALL_MS = 154.7809
MINIMUM_80_MS = 127.22315305283531
GAP_MS = FIX_WALL_MS - MINIMUM_80_MS
R25_INTERCEPT_MS = 5.8116652376308195
R25_SLOPE_MS_PER_LAYER = 4.54128743548135
R26_X_MS_PER_LAYER = 1.4048580051166937
R26_C_MS_PER_LAYER = 4.5413
LAYERS = 32
REFERENCE_BAND_TFLOPS = (77.0, 87.0)


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: r76_analyze.py EVIDENCE_ROOT OUTPUT_DIR")
    evidence_root = Path(sys.argv[1]).resolve()
    output = Path(sys.argv[2]).resolve()
    sys.path.insert(0, str(evidence_root / "evidence/p13-1218"))
    from r24_analyze import class_for

    analysis = json.loads(
        (evidence_root / "evidence/p13-1218/r33a2/analysis.json").read_text()
    )
    records = next(arm for arm in analysis["arms"] if arm["name"] == "978")["records"]
    per_rep = {id(rec): defaultdict(lambda: [0, 0]) for rec in records}
    with (evidence_root / "evidence/p13-1218/r33a2/profile_kernel_trace.csv").open(
        errors="replace", newline=""
    ) as handle:
        for row in csv.DictReader(handle):
            if row.get("Kind") != "KERNEL_DISPATCH":
                continue
            start = int(row["Start_Timestamp"])
            for rec in records:
                if rec["start_ns"] <= start <= rec["end_ns"]:
                    cls = class_for(row.get("Kernel_Name") or "")
                    per_rep[id(rec)][cls][0] += max(
                        0, int(row["End_Timestamp"]) - start
                    )
                    per_rep[id(rec)][cls][1] += 1
                    break
    shapes = {
        0: (3072, 977, 3072, 31),
        1: (3072, 977, 8192, 31),
        2: (5120, 977, 3072, 32),
        3: (16384, 977, 3072, 31),
    }
    flops_per_rep = sum(
        2 * M * N * K * launches for M, N, K, launches in shapes.values()
    )
    flops_tflops = flops_per_rep / 1e12
    class_medians = {}
    per_rep_rows = []
    for rec in records:
        row = {"round": rec["round"], "rep": rec["rep"], "wall_ms": rec["wall_ms"]}
        for cls in ("matrix_quant", "attention", "cache_write", "other"):
            row[cls + "_ms"] = per_rep[id(rec)][cls][0] / 1e6
        row["gpu_ms"] = sum(value[0] for value in per_rep[id(rec)].values()) / 1e6
        row["matrix_rate_tflops_per_s"] = flops_tflops / (row["matrix_quant_ms"] / 1000)
        row["coverage_ratio"] = row["gpu_ms"] / row["wall_ms"]
        per_rep_rows.append(row)
    for cls in ("matrix_quant", "attention", "cache_write", "other"):
        class_medians[cls] = statistics.median(row[cls + "_ms"] for row in per_rep_rows)
    wall_total = sum(rec["wall_ms"] for rec in records)
    gpu_total = sum(row["gpu_ms"] for row in per_rep_rows)
    coverage = gpu_total / wall_total
    fix_equivalents = {}
    for cls in ("matrix_quant", "attention", "cache_write", "other"):
        class_total = sum(per_rep[id(rec)][cls][0] for rec in records) / 1e6
        fix_equivalents[cls] = class_total / wall_total * FIX_WALL_MS
    unprofiled_fix = (1 - coverage) * FIX_WALL_MS
    rates = [row["matrix_rate_tflops_per_s"] for row in per_rep_rows]
    median_rate = statistics.median(rates)
    matrix_median = class_medians["matrix_quant"]
    attention_median = class_medians["attention"]
    reference_times = [flops_tflops / rate * 1000 for rate in REFERENCE_BAND_TFLOPS]
    matrix_savings = [matrix_median - value for value in reference_times]
    attention_half = attention_median / 2
    r25_depth_work = R25_SLOPE_MS_PER_LAYER * LAYERS
    r26_x_total = R26_X_MS_PER_LAYER * LAYERS
    r26_non_x_total = (R26_C_MS_PER_LAYER - R26_X_MS_PER_LAYER) * LAYERS
    fix_overhead = FIX_WALL_MS - R26_C_MS_PER_LAYER * LAYERS
    small_op_upper = fix_equivalents["other"] + fix_equivalents["cache_write"]
    matrix_midpoint_saving = statistics.mean(matrix_savings)
    candidates = [
        {
            "rank": 1,
            "name": "register-only softmax state attention",
            "predicted_saving_ms": attention_half,
            "saving_midpoint_ms": attention_half,
            "residual_gap_ms": GAP_MS - attention_half,
            "one_variable": "softmax state in registers with dynamic LDS <=32768 B and final VGPR <=256; no arithmetic-order change",
            "file_line_backing": [
                "evidence/p13-1218/cope-1220i.md:111",
                "evidence/p13-1218/r69-occupancy-read/terminal.md:11",
                "mlx/backend/rocm/flash_attention_wmma.hip:177-190,264-342,492-575,681-700",
            ],
            "discriminating_prediction": "Next profiler shows dynamic LDS <=32768 B, VGPR <=256, attention blocks-per-SM=2, and attention class <=19.176551 ms/step; any larger LDS, larger VGPR, one block, or arithmetic reorder fails the hypothesis.",
        },
        {
            "rank": 2,
            "name": "matrix/quant rate path",
            "predicted_saving_ms": matrix_savings,
            "saving_midpoint_ms": matrix_midpoint_saving,
            "residual_gap_ms": [GAP_MS - value for value in matrix_savings],
            "one_variable": "matrix/quant kernel rate only; attention and memory unchanged",
            "file_line_backing": [
                "evidence/p13-1218/r26a5/analysis.json:1-120",
                "evidence/p13-1218/r33a2/analysis.json:1098-1119",
                "mlx/backend/rocm/quantized/qmm.hip",
            ],
            "discriminating_prediction": "Next warm-path profile shows matrix rate within 77-87 TFLOP/s and matrix class <=79.5884708371948 ms with attention unchanged; rate below 77 or matrix median above 91.7777345 ms fails.",
        },
        {
            "rank": 3,
            "name": "small-op/staging bucket",
            "predicted_saving_ms": small_op_upper,
            "saving_midpoint_ms": small_op_upper,
            "residual_gap_ms": GAP_MS - small_op_upper,
            "one_variable": "small-op/staging launch overhead only; matrix and attention unchanged",
            "file_line_backing": [
                "evidence/p13-1218/r33a2/analysis.json:1098-1119",
                "evidence/p13-1218/r33a2/profile_kernel_trace.csv",
            ],
            "discriminating_prediction": "Next profile shows other+cache_write fix-equivalent <=13.949319718982524 ms with matrix and attention unchanged; no fall or a wall rise fails the upper-bound case.",
        },
    ]
    result = {
        "status": "R76_ZERO_CARD_READ",
        "fix_build": {
            "wall_ms": FIX_WALL_MS,
            "minimum_80_ms": MINIMUM_80_MS,
            "gap_ms": GAP_MS,
        },
        "r25_r26_restatement": {
            "r25_fit": "wall(L)=5.8116652376308195+4.54128743548135*L ms",
            "r25_depth_32_work_ms": r25_depth_work,
            "r26_x_ms_per_layer": R26_X_MS_PER_LAYER,
            "r26_c_ms_per_layer": R26_C_MS_PER_LAYER,
            "r26_x_32_total_ms": r26_x_total,
            "r26_non_x_32_total_ms": r26_non_x_total,
            "fix_overhead_ms": fix_overhead,
            "r26_read": "READ_C_NOT_MATMUL_BOUND",
            "r26_x_c_ratio": R26_X_MS_PER_LAYER / R26_C_MS_PER_LAYER,
        },
        "r33_warm_partition": {
            "coverage_ratio": coverage,
            "per_rep": per_rep_rows,
            "class_medians_ms": class_medians,
            "fix_wall_equivalents_ms": fix_equivalents,
            "unprofiled_fix_ms": unprofiled_fix,
        },
        "matrix_rate": {
            "flops_per_rep_tflops": flops_tflops,
            "median_tflops_per_s": median_rate,
            "reference_band_tflops_per_s": list(REFERENCE_BAND_TFLOPS),
            "gap_below_band_tflops_per_s": [
                REFERENCE_BAND_TFLOPS[0] - median_rate,
                REFERENCE_BAND_TFLOPS[1] - median_rate,
            ],
            "reference_band_time_ms": reference_times,
            "current_median_ms": matrix_median,
            "predicted_saving_ms": matrix_savings,
            "hardware_framing": "REFUSED",
        },
        "attention_live_member": {
            "median_ms": attention_median,
            "conditional_two_workgroup_ms": attention_half,
            "saving_ms": attention_half,
            "residual_gap_ms": GAP_MS - attention_half,
            "lds_budget_bytes": 32768,
            "final_vgpr_max": 256,
        },
        "ranked_candidates": candidates,
        "scope": "No build, GPU run, decode, PR, merge, answer-key change, precision move, anchor change, or vLLM touch. No phi4 candidate run before Cloudy's ruling.",
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "r76-partition.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "gap_ms": GAP_MS,
                "matrix_median_rate": median_rate,
                "matrix_gap_below_band": result["matrix_rate"][
                    "gap_below_band_tflops_per_s"
                ],
                "attention_residual_gap_ms": result["attention_live_member"][
                    "residual_gap_ms"
                ],
                "ranked_candidates": [
                    {
                        "rank": c["rank"],
                        "name": c["name"],
                        "predicted_saving_ms": c["predicted_saving_ms"],
                        "residual_gap_ms": c["residual_gap_ms"],
                    }
                    for c in candidates
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
