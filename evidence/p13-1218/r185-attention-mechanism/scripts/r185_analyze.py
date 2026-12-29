#!/usr/bin/env python3
"""Reproduce the R185 file-only attention mechanism read from banked traces."""

import csv
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()
R184A = ROOT / "evidence/p13-1218/r184a-20261222"


def load(path):
    return json.loads(path.read_text())


def rows_for(trace_dir):
    paths = sorted(trace_dir.rglob("*_kernel_trace.csv"))
    if len(paths) != 1:
        raise RuntimeError(f"expected one trace, got {paths}")
    with paths[0].open(errors="replace", newline="") as handle:
        return [
            row
            for row in csv.DictReader(handle)
            if row.get("Kind") == "KERNEL_DISPATCH"
        ]


def selected(rows, record, needle):
    return [
        row
        for row in rows
        if record["start_ns"] <= int(row["Start_Timestamp"]) <= record["end_ns"]
        and needle in row["Kernel_Name"]
    ]


def duration_ms(row):
    return max(0, int(row["End_Timestamp"]) - int(row["Start_Timestamp"])) / 1e6


def geometry(row):
    fields = [
        "Workgroup_Size_X",
        "Grid_Size_X",
        "Grid_Size_Y",
        "Grid_Size_Z",
        "VGPR_Count",
        "LDS_Block_Size",
        "Scratch_Size",
    ]
    return {field: int(row[field]) for field in fields}


def attention_values(rows, records, needle, expected_launches):
    values = []
    geometries = set()
    for record in records:
        chosen = selected(rows, record, needle)
        if len(chosen) != expected_launches:
            raise RuntimeError(
                f"{needle}: expected {expected_launches} launches, got {len(chosen)}"
            )
        values.append(sum(duration_ms(row) for row in chosen))
        for row in chosen:
            geometries.add(tuple(sorted(geometry(row).items())))
    if len(geometries) != 1:
        raise RuntimeError(f"{needle}: geometry changed across records")
    return values, dict(geometries.pop())


def unique_ints(text, pattern):
    values = sorted({int(value) for value in re.findall(pattern, text)})
    if len(values) != 1:
        raise RuntimeError(f"expected one value for {pattern}, got {values}")
    return values[0]


def main():
    reference_result = load(R184A / "results/01-reference-profiled.json")
    ours_result = load(R184A / "results/02-ours-profiled.json")
    reference_records = reference_result["records"]
    ours_records = [
        record
        for record in ours_result["reps"]
        if record.get("rep") != 0 and not record.get("error")
    ]
    if len(reference_records) != 10 or len(ours_records) != 4:
        raise RuntimeError("unexpected steady record counts")
    reference_rows = rows_for(R184A / "traces/01-reference-profiled")
    ours_rows = rows_for(R184A / "traces/02-ours-profiled")
    reference_values, reference_geometry = attention_values(
        reference_rows, reference_records, "flash_attn_ext_f16", 32
    )
    ours_values, ours_geometry = attention_values(
        ours_rows, ours_records, "kernel_sdpa_flash_wmma", 31
    )
    reference_mean = statistics.mean(reference_values)
    ours_mean = statistics.mean(ours_values)
    reference_display = round(reference_mean, 3)
    ours_display = round(ours_mean, 3)
    excess_display = round(ours_display - reference_display, 3)
    log = (R184A / "logs/02-ours-profiled.log").read_text(errors="replace")
    dynamic_lds = unique_ints(log, r"dynamic_smem=(\d+)")
    registers = unique_ints(log, r"registers=(\d+)")
    blocks_per_cu = unique_ints(log, r"blocks_per_CU=(\d+)")
    if (dynamic_lds, registers, blocks_per_cu) != (32768, 240, 2):
        raise RuntimeError("unexpected occupancy log values")
    reference_workgroup = reference_geometry["Workgroup_Size_X"]
    ours_workgroup = ours_geometry["Workgroup_Size_X"]
    reference_threads = (
        reference_geometry["Grid_Size_X"]
        * reference_geometry["Grid_Size_Y"]
        * reference_geometry["Grid_Size_Z"]
        * reference_workgroup
    )
    ours_threads = (
        ours_geometry["Grid_Size_X"]
        * ours_geometry["Grid_Size_Y"]
        * ours_geometry["Grid_Size_Z"]
        * ours_workgroup
    )
    reference_register_demand = reference_workgroup * reference_geometry["VGPR_Count"]
    ours_register_demand = ours_workgroup * ours_geometry["VGPR_Count"]
    target_blocks = blocks_per_cu * 2
    target_lds = 65536 // target_blocks
    target_vgpr = 65536 // (target_blocks * ours_workgroup)
    expected_ms = ours_display * blocks_per_cu / target_blocks
    analysis = {
        "status": "FILE_ONLY_PREDICTION_NOT_MEASURED",
        "controls": {
            "build": "NOT_RUN",
            "decode": "FROZEN",
            "gpu_run": "NOT_RUN",
            "card": "NONE",
            "pr": "NOT_RUN",
            "merge": "NOT_RUN",
            "vllm": "UNTOUCHED",
        },
        "basis": {
            "source_head": "8125af89da04efeda9c314459edb220d06055fd0",
            "execution_source_head": ours_result["repo_head"],
            "wheel_md5": ours_result["wheel_so_md5"],
            "prompt_sha256": ours_result["prompt_sha256"],
            "profiler_md5": ours_result["profiler_md5"],
            "reference_records": len(reference_records),
            "reference_window": "all 10 client records including warmup index 0, matching the ruling basis",
            "ours_steady_records": len(ours_records),
            "ours_window": "reps 1 through 4; cold rep 0 excluded",
            "rounding": "raw timestamp sums are retained; display values are rounded to three decimals and excess is subtracted from displayed values",
        },
        "attention": {
            "reference": {
                "ms_per_pass_raw_mean": reference_mean,
                "ms_per_pass_display": reference_display,
                "ms_per_pass_by_record": reference_values,
                "launches_per_pass": 32,
                "geometry": reference_geometry,
            },
            "ours": {
                "ms_per_pass_raw_mean": ours_mean,
                "ms_per_pass_display": ours_display,
                "ms_per_pass_by_record": ours_values,
                "launches_per_pass": 31,
                "geometry": ours_geometry,
            },
            "excess_ms_per_pass_display": excess_display,
            "reference_per_launch_ms_display": reference_display / 32,
            "ours_per_launch_ms_display": ours_display / 31,
            "per_launch_ratio_display": (ours_display / 31) / (reference_display / 32),
            "trace_lds_caveat": "LDS_Block_Size is a trace field; the ours runtime dynamic request comes from the launcher occupancy log and is not interchangeable with that field",
        },
        "resource_arithmetic": {
            "reference_launched_threads": reference_threads,
            "ours_launched_threads": ours_threads,
            "launched_thread_ratio": ours_threads / reference_threads,
            "reference_register_demand_per_workgroup": reference_register_demand,
            "ours_register_demand_per_workgroup": ours_register_demand,
            "register_demand_ratio": ours_register_demand / reference_register_demand,
            "ours_dynamic_lds_bytes": dynamic_lds,
            "ours_blocks_per_cu": blocks_per_cu,
            "ours_vgpr": registers,
            "ours_scratch_bytes": ours_geometry["Scratch_Size"],
            "reference_scratch_bytes": reference_geometry["Scratch_Size"],
        },
        "mechanism": {
            "finding": "FIXED_TILE_AND_WORKGROUP_RESOURCE_SHAPE, NOT_LAUNCH_COUNT",
            "our_sites": [
                "mlx/backend/rocm/flash_attention_wmma.hip:107-117",
                "mlx/backend/rocm/flash_attention_wmma.hip:189-203",
                "mlx/backend/rocm/flash_attention_wmma.hip:914-921",
                "mlx/backend/rocm/flash_attention_wmma.hip:983-1019",
                "mlx/backend/rocm/flash_attention_wmma.hip:1143-1152",
            ],
            "reference_sites": [
                "evidence/p13-1218/reference-source/fattn-mma-f16.cuh:143-177",
                "evidence/p13-1218/reference-source/fattn-mma-f16.cuh:1844-1845",
                "evidence/p13-1218/reference-source/fattn-mma-f16.cuh:1931-1933",
                "evidence/p13-1218/reference-source/fattn-mma-f16.cuh:2087-2114",
            ],
            "fixed_by_us": "default instantiation 128/64/64/128 for D/BLOCK_M/BLOCK_N/BLOCK_DW, with KEY128=false, M_CHUNKS=1, SPLIT_COUNT=1 and a 128-thread four-wave launch",
            "reference_varies": "measured instantiation 128/128/16/4 for DKQ/DV/ncols1/ncols2; the template varies these parameters and selects the MMA configuration",
        },
        "prediction": {
            "id": "R185-PREDICTION-1",
            "status": "NOT_MEASURED",
            "model": "inverse active blocks with a labelled 65536-register capacity budget; not a measured wall",
            "candidate_resource_targets": {
                "dynamic_lds_bytes_at_most": target_lds,
                "vgpr_at_most_at_128_threads": target_vgpr,
                "blocks_per_cu": target_blocks,
            },
            "current_ms_per_pass_display": ours_display,
            "expected_ms_per_pass": expected_ms,
            "expected_reduction_ms_per_pass": ours_display - expected_ms,
            "reference_ms_per_pass_display": reference_display,
            "residual_to_reference_ms_per_pass": round(
                expected_ms - reference_display, 4
            ),
            "graded_need_ms_per_pass": [7.41, 8.92],
            "requirements": [
                "bit-identical token stream and logits",
                "no precision change",
                "matrix and decode classes unchanged",
                "occupancy query and resource targets printed",
            ],
            "falsifiers": [
                "attention share above the expected value",
                "a moved output digest",
                "a missed resource target",
                "a change outside the attention class",
            ],
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )
    terminal = [
        "# R185 attention mechanism read",
        "",
        "STATUS=FILE_ONLY_PREDICTION_NOT_MEASURED BUILD=NOT_RUN GPU_RUN=NOT_RUN DECODE=FROZEN CARD=NONE PR=NOT_RUN MERGE=NOT_RUN VLLM=UNTOUCHED",
        f"BASIS=source_head={analysis['basis']['source_head']} wheel_md5={analysis['basis']['wheel_md5']} reference_records=10 ours_steady_records=4",
        "WINDOWS=reference_all_10_records_including_warmup_index_0 ours_steady_reps_1_to_4_cold_rep_0_excluded",
        f"MEASURED=reference={reference_display} ms/pass ours={ours_display} ms/pass excess={excess_display} ms/pass launches=32_vs_31",
        f"GEOMETRY=reference_workgroup={reference_workgroup} ours_workgroup={ours_workgroup} reference_grid=15872x4 ours_grid=3072x16 reference_vgpr={reference_geometry['VGPR_Count']} ours_vgpr={registers} reference_scratch={reference_geometry['Scratch_Size']} ours_scratch={ours_geometry['Scratch_Size']}",
        f"RESOURCE=ours_dynamic_lds={dynamic_lds} ours_blocks_per_cu={blocks_per_cu} ours_register_demand={ours_register_demand} reference_register_demand={reference_register_demand} launched_thread_ratio={ours_threads / reference_threads}",
        "MECHANISM=our default template fixes tile=128/64/64/128 for D/BLOCK_M/BLOCK_N/BLOCK_DW with KEY128=false M_CHUNKS=1 SPLIT_COUNT=1 and a four-wave launch; reference tile=128/128/16/4 for DKQ/DV/ncols1/ncols2 and the template varies configuration",
        "SITES=mlx/backend/rocm/flash_attention_wmma.hip:107-117,189-203,914-921,983-1019,1143-1152; evidence/p13-1218/reference-source/fattn-mma-f16.cuh:143-177,1844-1845,1931-1933,2087-2114",
        "CAVEAT=trace LDS_Block_Size is not the runtime dynamic LDS request; no zero-LDS claim is made for the reference",
        f"PREDICTION=R185-PREDICTION-1 NOT_MEASURED model=inverse_active_blocks target_blocks_per_cu={target_blocks} target_dynamic_lds_at_most={target_lds} target_vgpr_at_most={target_vgpr} expected_attention_share={expected_ms} ms/pass expected_reduction={ours_display - expected_ms} ms/pass",
        f"PREDICTION_CONTEXT=residual_to_reference={expected_ms - reference_display:.4f} ms/pass graded_need=7.41-8.92 ms/pass; other classes must remain unchanged",
        "FALSIFIERS=attention share above expected value, moved output digest, missed resource target, or change outside attention class",
        "NO_SPEED_CLAIM; no build, card, PR, merge, board relabel, or anchor change",
    ]
    (OUT / "terminal.md").write_text("\n".join(terminal) + "\n")
    html_parts = [
        '<!doctype html><html><head><meta charset="utf-8"><title>R185 attention mechanism</title></head><body>',
        "<h1>R185 attention mechanism read</h1>",
        "<p>Status: file-only prediction, not measured. Build: NOT_RUN. Decode: FROZEN. Card: NONE. PR and merge: NOT_RUN.</p>",
        "<h2>Measured basis</h2>",
        f"<p>Reference attention is {reference_display} ms/pass over {len(reference_records)} client records, including warmup index 0, and 32 launches per pass. Our four steady records, reps 1 through 4 with cold rep 0 excluded, average {ours_display} ms/pass over 31 launches per pass. The displayed excess is {excess_display} ms/pass.</p>",
        f"<p>Reference geometry is workgroup {reference_workgroup}, grid 15872x4, VGPR {reference_geometry['VGPR_Count']}, scratch {reference_geometry['Scratch_Size']} B. Our geometry is workgroup {ours_workgroup}, grid 3072x16, VGPR {registers}, scratch {ours_geometry['Scratch_Size']} B. The launcher reports dynamic LDS {dynamic_lds} B and {blocks_per_cu} blocks per CU.</p>",
        "<h2>Mechanism</h2>",
        "<p>Our default template fixes the instantiation 128/64/64/128 for D/BLOCK_M/BLOCK_N/BLOCK_DW, with KEY128=false, M_CHUNKS=1 and SPLIT_COUNT=1 at mlx/backend/rocm/flash_attention_wmma.hip:107-117. The host fixes BM=64 and BN=64 and derives the four-wave launch at lines 983-1019. The shared-memory layout and global scratch are at lines 189-203 and the default request is calculated at lines 914-921.</p>",
        "<p>The reference template instead varies DKQ, DV, ncols1 and ncols2; the measured instantiation is 128/128/16/4. It selects its configuration at evidence/p13-1218/reference-source/fattn-mma-f16.cuh:143-177 and 1844-1845. The measured form uses 32 threads and a larger grid, while our fixed form uses 128 threads and a smaller grid.</p>",
        f"<p>The launch count is not the mechanism. Our register demand is {ours_register_demand} per workgroup against {reference_register_demand} for the reference, and our launched-thread count is {ours_threads / reference_threads:.6f} times the reference count. The trace LDS field is not treated as a runtime LDS measurement; our dynamic request comes from the occupancy log.</p>",
        "<h2>One discriminating prediction</h2>",
        f"<p>R185-PREDICTION-1 is NOT_MEASURED. If a reference-shaped resource repair reaches {target_blocks} blocks per CU with dynamic LDS at most {target_lds} B and VGPR at most {target_vgpr} at 128 threads, the inverse-active-blocks model predicts attention share {expected_ms} ms/pass, a reduction of {ours_display - expected_ms} ms/pass from {ours_display} ms/pass. The residual to the reference display is {expected_ms - reference_display:.4f} ms/pass. Bit-identical token and logits outputs, no precision change, and unchanged matrix and decode classes are mandatory.</p>",
        "<p>A share above the expected value, a moved output digest, a missed resource target, or a change outside the attention class falsifies the prediction. This is not a speed claim and no build has started.</p>",
        "</body></html>",
    ]
    (OUT / "report.html").write_text("".join(html_parts) + "\n")
    print(
        json.dumps(
            {
                "status": analysis["status"],
                "reference_ms_per_pass": reference_display,
                "ours_ms_per_pass": ours_display,
                "expected_ms_per_pass": expected_ms,
                "output": str(OUT),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
