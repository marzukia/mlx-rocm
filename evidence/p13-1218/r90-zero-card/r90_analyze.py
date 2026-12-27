#!/usr/bin/env python3
"""Zero-card R90 read of the preserved R89 and R87 trace CSVs."""

import csv
import json
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
R89 = ROOT / "evidence/p13-1218/r89-attempt2"
R87 = ROOT / "evidence/p13-1218/r87-attempt1"


def rows(path):
    with path.open(newline="") as handle:
        return [
            row
            for row in csv.DictReader(handle)
            if row.get("Kind") == "KERNEL_DISPATCH"
        ]


def duration_ms(row):
    return (int(row["End_Timestamp"]) - int(row["Start_Timestamp"])) / 1e6


def grouped(rows, key_fields):
    groups = {}
    for row in rows:
        key = tuple(row[field] for field in key_fields)
        groups.setdefault(key, []).append(row)
    result = []
    for key, group in groups.items():
        durations = [duration_ms(row) for row in group]
        item = dict(zip(key_fields, key))
        item.update(
            launches=len(group),
            total_ms=sum(durations),
            mean_ms=statistics.mean(durations),
            median_ms=statistics.median(durations),
            min_ms=min(durations),
            max_ms=max(durations),
        )
        result.append(item)
    return sorted(result, key=lambda item: (item["Kernel_Name"], item["Grid_Size_X"]))


def main():
    default = rows(next((R89 / "trace-default/gpu").glob("*_kernel_trace.csv")))
    alternative = rows(next((R89 / "trace-alternative/gpu").glob("*_kernel_trace.csv")))
    fix = rows(next((R87 / "trace-fix/gpu").glob("*_kernel_trace.csv")))
    reference = rows(next((R87 / "trace-reference/gpu").glob("*_kernel_trace.csv")))
    store = []
    for arm, source in (("default", default), ("alternative", alternative)):
        selected = [
            row
            for row in source
            if "kernel_sdpa_flash_wmma" in row["Kernel_Name"]
            or "kernel_sdpa_flash_opt" in row["Kernel_Name"]
            or row["Kernel_Name"].startswith("Cijk_")
        ]
        for item in grouped(
            selected,
            [
                "Kernel_Name",
                "Grid_Size_X",
                "LDS_Block_Size",
                "Scratch_Size",
                "VGPR_Count",
                "Workgroup_Size_X",
            ],
        ):
            item["arm"] = arm
            if "kernel_sdpa_flash_wmma" in item["Kernel_Name"]:
                item["class"] = "WMMA"
            elif "kernel_sdpa_flash_opt" in item["Kernel_Name"]:
                item["class"] = "flash_opt"
            else:
                item["class"] = "Cijk"
            store.append(item)
    reference_grid = grouped(
        [row for row in reference if "flash_attn_ext_f16" in row["Kernel_Name"]],
        ["Kernel_Name", "Grid_Size_X"],
    )
    for item in reference_grid:
        item["ms_per_10_passes"] = item["total_ms"] / 10
        item["ms_per_launch"] = item["mean_ms"]
    census = {}
    for leg, source in (("fix", fix), ("reference", reference)):
        pairs = Counter((row["Queue_Id"], row["Stream_Id"]) for row in source)
        pair, count = pairs.most_common(1)[0]
        census[leg] = {
            "rows": len(source),
            "dominant_queue_stream_pair": list(pair),
            "rows_on_pair": count,
            "other_pair_counts": {
                f"{queue}/{stream}": count for (queue, stream), count in pairs.items()
            },
        }
    fix_ms_per_pass = 38.2
    reference_ms_per_pass = 3.5688
    flash_opt_ms_per_pass = 203.1959
    causal_work_gflop_per_layer = 5.8766
    layers = 32
    causal_work_gflop = causal_work_gflop_per_layer * layers
    causal = {
        "causal_work_gflop_per_layer_attention": causal_work_gflop_per_layer,
        "layers": layers,
        "causal_work_gflop_per_pass": causal_work_gflop,
        "fix_ms_per_pass": fix_ms_per_pass,
        "fix_causal_rate_tflops": causal_work_gflop / fix_ms_per_pass,
        "fix_full_square_rate_tflops_context_only": (2 * causal_work_gflop)
        / fix_ms_per_pass,
        "reference_ms_per_pass": reference_ms_per_pass,
        "reference_rate_tflops": causal_work_gflop / reference_ms_per_pass,
        "flash_opt_ms_per_pass": flash_opt_ms_per_pass,
        "flash_opt_rate_tflops": causal_work_gflop / flash_opt_ms_per_pass,
        "reference_wmma_gap_x": (causal_work_gflop / reference_ms_per_pass)
        / (causal_work_gflop / fix_ms_per_pass),
        "reference_flash_opt_gap_x": (causal_work_gflop / reference_ms_per_pass)
        / (causal_work_gflop / flash_opt_ms_per_pass),
        "ceiling_ms_per_pass": fix_ms_per_pass - reference_ms_per_pass,
        "source_verdict": "OUTCOME_A_MASKED",
        "outcome_b_if_full_square": "roughly half the 34.63 ms/pass prize is a masking defect reachable without a new kernel; the 4-minute build waits",
        "pre_r92_basis": {
            "normalized_work_gflop_per_launch": 5.88,
            "fix_causal_rate_tflops": 4.771727748691099,
            "reference_rate_tflops": 52.723604572965705,
            "flash_opt_rate_tflops": 1.85,
        },
    }
    result = {
        "status": "R90_ZERO_CARD_FILE_READ",
        "store_rows": store,
        "reference_grid_split": reference_grid,
        "census": census,
        "cloudy_census_inputs": {
            "fix_rows_on_one_pair": 25318,
            "fix_rows": 26825,
            "reference_rows_on_one_pair": 12784,
            "reference_rows": 12855,
            "complete_prefill_busy_ms": 116.885,
            "complete_prefill_span_ms": 124.5,
            "busy_span_ratio": 0.9388,
            "host_tail_caveat": "154.78 ms wall versus 124.5 ms in-pass span",
        },
        "causal": causal,
        "source_scope_note": "kernels/scaled_dot_product_attention.cpp is absent at this head; the WMMA call is mlx/backend/rocm/scaled_dot_product_attention.cpp:256 (line 257 is #endif), mask construction is mlx/fast.cpp:836-850, and kernel use is mlx/backend/rocm/flash_attention_wmma.hip:236-242,357-388,643-766.",
        "pre_build_constraint": {
            "flash_opt_dynamic_lds_bytes": 32768,
            "flash_opt_vgpr": 248,
            "flash_opt_rate_tflops": causal["flash_opt_rate_tflops"],
            "flash_opt_rate_basis": "causal work; the prior 1.85 full-square value is context only",
            "flash_opt_ms_per_pass": flash_opt_ms_per_pass,
            "requirement": "any compact-KV candidate must state how its inner loop differs from flash_opt at file:line",
        },
    }
    (OUT / "r90-analysis.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# R90 zero-card attention read",
        "",
        "STATUS: R90_ZERO_CARD_FILE_READ. No card run, build, PR merge, decode, answer-key change, vLLM touch, or anchor change.",
        "",
        "## Causal masking fork",
        "",
        "SOURCE VERDICT: OUTCOME_A_MASKED. The graded path passes do_causal_ at mlx/backend/rocm/scaled_dot_product_attention.cpp:256; line 257 is #endif. The host accepts do_causal and dispatches the true causal template at mlx/backend/rocm/flash_attention_wmma.hip:678-766. The device breaks whole K blocks at :236-242 and applies causal limits while forming and reducing scores at :357-388. This is causal banding, not a full 978x978 square with half discarded.",
        "",
        "MASK CONSTRUCTION: mlx/fast.cpp:836-850 constructs the causal mask with arange, expand_dims, and greater_equal; :745-747 sets do_causal for mask_mode=causal. The requested kernels/scaled_dot_product_attention.cpp path is absent at this head, so no missing file was inferred.",
        "",
        "REFERENCE: the traced flash_attn_ext_f16 family carries a mask pointer at $HOME/projects/attport/ref-src/fattn-mma-f16.cuh:1928-1929 and passes it into the tile at :1948-1954. The mask scan can skip KV tiles at $HOME/projects/attport/ref-src/fattn-common.cuh:1120-1137. The banked reference log prints causal attn = 1 at evidence/p13-1218/r51-reference-profile/attempt2/plain-rep0/run.log:120. The traced template has no literal causal flag; the mask pointer and run flag are the evidence.",
        "",
        f"ARITHMETIC: causal work = {causal_work_gflop_per_layer} GFLOP per layer-attention x {layers} layers = {causal_work_gflop} GFLOP per pass. WMMA = {causal_work_gflop} / {fix_ms_per_pass} ms = {causal['fix_causal_rate_tflops']:.2f} TFLOP/s; flash_opt = {causal_work_gflop} / {flash_opt_ms_per_pass} ms = {causal['flash_opt_rate_tflops']:.2f} TFLOP/s; REFERENCE prefill = {causal_work_gflop} / {reference_ms_per_pass} ms = {causal['reference_rate_tflops']:.2f} TFLOP/s. Reference/WMMA gap = {causal['reference_wmma_gap_x']:.1f}x; reference/flash_opt gap = {causal['reference_flash_opt_gap_x']:.0f}x. The prior 4.77 and 1.85 values are superseded basis context. The honest ceiling is {causal['ceiling_ms_per_pass']:.4f} ms/pass, rounded to 34.63.",
        "",
        "OUTCOME A = masked: the rate gap is real and a compaction/structure build is the lever. OUTCOME B = full square: roughly half the 34.63 ms/pass prize is a masking defect reachable without a new kernel, and the 4-minute build waits. The source read selects A.",
        "",
        "## Store reconciliation",
        "",
        "The R89 CSV columns are printed per kernel/grid row. LDS_Block_Size=0 is a profiler field, not proof that the host's 60,420 B allocation formula is measured.",
        "",
        "| arm | class | grid_x | launches | LDS_Block_Size | Scratch_Size | VGPR | total_ms | mean_ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in store:
        lines.append(
            f"| {item['arm']} | {item['class']} | {item['Grid_Size_X']} | {item['launches']} | {item['LDS_Block_Size']} | {item['Scratch_Size']} | {item['VGPR_Count']} | {item['total_ms']:.6f} | {item['mean_ms']:.9f} |"
        )
    lines += [
        "",
        "STORE VERDICT: the WMMA kernel's profiler-visible store is Scratch_Size=288 B with LDS_Block_Size=0. flash_opt pays LDS_Block_Size=32768 B and Scratch_Size=2064 B. The Cijk rows pay LDS_Block_Size=25600 B with Scratch_Size=0. The 60,420 B WMMA dynamic-LDS figure remains a host allocation model, not a measured running-kernel footprint. Therefore the shrink-LDS-to-32768 B premise does not describe the kernel being run and any candidate must be re-specified.",
        "",
        "## Independent reference grid split",
        "",
        "| kernel | grid_x | launches | total_ms | ms_per_10_passes | mean_ms_per_launch |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for item in reference_grid:
        if item["Grid_Size_X"] in {"8192", "7680"}:
            lines.append(
                f"| flash_attn_ext_f16 | {item['Grid_Size_X']} | {item['launches']} | {item['total_ms']:.6f} | {item['ms_per_10_passes']:.7f} | {item['ms_per_launch']:.9f} |"
            )
    lines += [
        "",
        "The grid_x=8192 row is PREFILL: 320 launches over 10 passes, 35.688409 ms total, 3.5688409 ms/pass. The grid_x=7680 row is one-token DECODE: 320 launches over 10 passes, 58.305444 ms total, 5.8305444 ms/pass. These are name+grid+duration re-derivations, not a single-reader attribution.",
        "",
        "## Census and conversion limit",
        "",
        f"FIX dominant pair {census['fix']['dominant_queue_stream_pair']} carries {census['fix']['rows_on_pair']} of {census['fix']['rows']} rows. REFERENCE dominant pair {census['reference']['dominant_queue_stream_pair']} carries {census['reference']['rows_on_pair']} of {census['reference']['rows']} rows. Cloudy's complete-prefill census is busy/span = 116.885/124.5 = 0.9388. The host-tail caveat is 154.78 ms wall versus 124.5 ms in-pass span; a sum/wall ratio cannot establish serialisation.",
        "",
        "## Pre-build constraint and test",
        "",
        f"flash_opt already reports exactly 32768 B dynamic LDS, 248 VGPR, and 203.1959 ms/pass at {causal['flash_opt_rate_tflops']:.2f} TFLOP/s on the corrected causal-work basis. Fitting the memory budget demonstrably does not buy speed. Any compact-KV candidate must state how its inner loop differs from flash_opt at file:line, using mlx/backend/rocm/flash_attention.hip:35-80 and :480-545 as the launch-site reference, or it is the same kernel with a smaller buffer.",
        "",
        "PREDICTION: a candidate that only shrinks LDS while preserving the existing causal inner loop will remain in the flash_opt 0.93 TFLOP/s causal-basis class and will not close the 34.63 ms/pass ceiling; a different inner loop is required.",
        "",
        "CHEAPEST TEST: 0 card minutes for this paper read. If Cloudy orders a runtime discriminator, one 4-minute build plus one 1-minute paired phi4 run = 5 card minutes; not started.",
        "",
        "PERCENTAGE=NONE WALL_SENTENCE=NONE BUILD=NONE PR_MERGE=NONE DECODE_FROZEN=true ANSWER_KEY=UNCHANGED VLLM=UNTOUCHED ANCHOR=UNCHANGED",
        "",
    ]
    (OUT / "terminal.md").write_text("\n".join(lines))
    print(
        json.dumps(
            {
                "status": result["status"],
                "store_rows": len(store),
                "reference_grid_rows": len(reference_grid),
                "causal": causal,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
