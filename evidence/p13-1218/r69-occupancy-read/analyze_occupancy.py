#!/usr/bin/env python3
"""Reproduce the R69 CPU-only trace and occupancy-budget read."""

import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TRACE_REL = Path(
    "evidence/p13-1218/r55-phi4/profile/phi4-mini/trace/1962780_kernel_trace.csv"
)
TRACE = ROOT / TRACE_REL
FIELDS = (
    "Kernel_Name",
    "LDS_Block_Size",
    "VGPR_Count",
    "Accum_VGPR_Count",
    "Workgroup_Size_X",
    "Grid_Size_X",
    "Grid_Size_Y",
    "Grid_Size_Z",
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def geometry(row):
    values = {field: row[field] for field in FIELDS}
    for field in FIELDS[1:]:
        values[field] = int(values[field])
    values["actual_blocks"] = (
        (values["Grid_Size_X"] // values["Workgroup_Size_X"])
        * values["Grid_Size_Y"]
        * values["Grid_Size_Z"]
    )
    values["threads_per_launch"] = (
        values["Grid_Size_X"] * values["Grid_Size_Y"] * values["Grid_Size_Z"]
    )
    values["registers_per_block"] = values["VGPR_Count"] * values["Workgroup_Size_X"]
    return values


def lds_blocks(bytes_per_block, capacity=65536):
    return capacity // bytes_per_block if bytes_per_block else None


def register_blocks(registers_per_block, capacity=65536):
    return capacity // registers_per_block if registers_per_block else None


def main():
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "occupancy-read.json"
    attention = Counter()
    dense = Counter()
    with TRACE.open(newline="") as handle:
        for row in csv.DictReader(handle):
            name = row.get("Kernel_Name", "")
            if "kernel_sdpa_flash_wmma" in name:
                attention[tuple(row[field] for field in FIELDS)] += 1
            elif "Cijk_" in name:
                dense[tuple(row[field] for field in FIELDS)] += 1
    attention_rows = [
        geometry(dict(zip(FIELDS, key))) | {"dispatches": count}
        for key, count in attention.items()
    ]
    dense_rows = [
        geometry(dict(zip(FIELDS, key))) | {"dispatches": count}
        for key, count in dense.items()
    ]
    if len(attention_rows) != 1 or len(dense_rows) != 3:
        raise RuntimeError(
            f"unexpected trace geometry counts: attention={len(attention_rows)} dense={len(dense_rows)}"
        )
    attention_row = attention_rows[0]
    dense_rows.sort(key=lambda row: row["actual_blocks"])
    bm, bn, dw = 64, 64, 128
    current_lds = (
        2 * bm * 4
        + bm * (dw + 4) * 2
        + bn * (dw + 4) * 2
        + bm * (bn + 4) * 4
        + 32 * (dw + 4) * 2
        + bm * 4
        + 4
    )
    k2_bytes = 32 * (dw + 4) * 2
    shared_s_bytes = bm * (bn + 4) * 4
    q_padding_bytes = bm * 4 * 2
    kv_padding_bytes = bn * 4 * 2
    relocated_state_bytes = 2 * bm * 4 + bm * 4 + 4
    compact_lds = (
        current_lds
        - k2_bytes
        - shared_s_bytes
        - q_padding_bytes
        - kv_padding_bytes
        - relocated_state_bytes
    )
    current_registers = attention_row["registers_per_block"]
    target_vgpr = 128
    target_registers = target_vgpr * attention_row["Workgroup_Size_X"]
    result = {
        "status": "CPU_ONLY_ZERO_CARD_READ_NO_GPU_NO_MODEL_LOAD_NO_BUILD",
        "source_trace": str(TRACE_REL),
        "source_trace_sha256": sha256(TRACE),
        "repo_head": subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip(),
        "trace_geometry": {"attention": attention_row, "dense": dense_rows},
        "grid_mapping": "actual_blocks=(Grid_Size_X/Workgroup_Size_X)*Grid_Size_Y*Grid_Size_Z; profiler Grid_Size_X is total threads along X, not a block count",
        "occupancy_budget_model": {
            "lds_capacity_source": "evidence/p13-1218/r67-headroom/attempt2/candidate-build.log: [mlx-rocm] bound HIP device 0: gfx1201 cus=32 warp=32 lds=64KB",
            "assumption": "LDS capacity 65536 B is banked from evidence/p13-1218/r67-headroom/attempt2/candidate-build.log device line (cus=32, lds=64KB); register capacity 65536 is illustrative; the trace does not measure blocks-per-SM and no new hardware query was made",
            "attention_lds_blocks": lds_blocks(current_lds),
            "attention_register_blocks": register_blocks(current_registers),
            "dense_lds_blocks": [
                lds_blocks(row["LDS_Block_Size"]) for row in dense_rows
            ],
            "dense_register_blocks": [
                register_blocks(row["registers_per_block"]) for row in dense_rows
            ],
        },
        "lds_layout": {
            "current_dynamic_bytes": current_lds,
            "trace_reported_attention_lds": attention_row["LDS_Block_Size"],
            "dense_trace_lds_bytes": [row["LDS_Block_Size"] for row in dense_rows],
            "k2_removal_bytes": k2_bytes,
            "shared_s_v_staging_removal_bytes": shared_s_bytes,
            "remaining_q_kv_padding_removal_bytes": q_padding_bytes + kv_padding_bytes,
            "relocated_softmax_state_bytes": relocated_state_bytes,
            "compact_candidate_bytes": compact_lds,
            "source_sites": "mlx/backend/rocm/flash_attention_wmma.hip:112,177-190,264-342,492-575,681-700,741",
        },
        "register_layout": {
            "attention_vgpr": attention_row["VGPR_Count"],
            "dense_vgpr": sorted({row["VGPR_Count"] for row in dense_rows}),
            "current_registers_per_128_thread_block": current_registers,
            "candidate_launch_bounds": "__launch_bounds__(128, 4) at flash_attention_wmma.hip:112",
            "target_vgpr": target_vgpr,
            "target_registers_per_128_thread_block": target_registers,
            "register_saving_per_block": current_registers - target_registers,
            "illustrative_register_blocks_before": register_blocks(current_registers),
            "illustrative_register_blocks_after": register_blocks(target_registers),
        },
        "candidate_changes": [
            {
                "name": "compact the dynamic LDS layout without changing WMMA arithmetic order",
                "budget": f"{current_lds} -> {compact_lds} B LDS; baseline {attention_row['VGPR_Count']} VGPR / {current_registers} registers per 128-thread block, with {relocated_state_bytes} B of state relocated and final VGPR to be printed",
                "prediction": "Under the labeled 65536-B LDS and 65536-register models, blocks-per-SM rises from 1 to 2 if final VGPR is at most 256.",
                "falsification": "FAIL if the next profiler reports dynamic LDS above 32768 B, VGPR above 256, or attention blocks-per-SM remains 1; any arithmetic reorder is a gate deviation.",
            },
            {
                "name": "cap the kernel register allocation with launch bounds",
                "budget": f"{attention_row['VGPR_Count']} -> {target_vgpr} VGPR; {current_registers} -> {target_registers} registers per 128-thread block",
                "prediction": "Under the labeled 65536-register model, the register-limited ceiling rises from 3 to 4 blocks; the current LDS layout still masks this gain at 1 block.",
                "falsification": "FAIL if VGPR_Count exceeds 128 or the register-limited ceiling does not rise when LDS is not the limiting resource.",
            },
        ],
        "scope": "No GPU, model load, build, PR, answer-key change, precision move, or anchor change. No build until Cloudy rules.",
    }
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "attention": attention_row,
                "dense_blocks": [row["actual_blocks"] for row in dense_rows],
                "current_lds": current_lds,
                "compact_lds": compact_lds,
                "current_vgpr": attention_row["VGPR_Count"],
                "target_vgpr": target_vgpr,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
