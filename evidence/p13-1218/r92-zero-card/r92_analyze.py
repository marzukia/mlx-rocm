#!/usr/bin/env python3
"""Reproducible zero-card R92 launch-config and candidate-budget read."""

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
TRACE = (
    ROOT / "evidence/p13-1218/r87-attempt1/trace-reference/gpu/2082629_kernel_trace.csv"
)
WMMA = ROOT / "mlx/backend/rocm/flash_attention_wmma.hip"
DEVICE = ROOT / "mlx/backend/rocm/device.cpp"

FIELDS = [
    "Kernel_Name",
    "Grid_Size_X",
    "Grid_Size_Y",
    "Grid_Size_Z",
    "Workgroup_Size_X",
    "Workgroup_Size_Y",
    "Workgroup_Size_Z",
    "LDS_Block_Size",
    "Scratch_Size",
    "VGPR_Count",
    "Accum_VGPR_Count",
]


def duration_ms(row):
    return (int(row["End_Timestamp"]) - int(row["Start_Timestamp"])) / 1e6


def reference_configs():
    groups = defaultdict(list)
    with TRACE.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if (
                row.get("Kind") == "KERNEL_DISPATCH"
                and "flash_attn" in row["Kernel_Name"]
            ):
                groups[tuple(row[field] for field in FIELDS)].append(row)
    result = []
    for key, rows in groups.items():
        item = dict(zip(FIELDS, key))
        durations = [duration_ms(row) for row in rows]
        item.update(
            launches=len(rows),
            total_ms=sum(durations),
            mean_ms=statistics.mean(durations),
            ms_per_10_passes=sum(durations) / 10,
        )
        if item["Kernel_Name"].startswith("void flash_attn_ext_f16"):
            item["class"] = (
                "prefill"
                if item["Grid_Size_X"] == "8192"
                else "decode"
                if item["Grid_Size_X"] == "7680"
                else "other_ext"
            )
        elif "flash_attn_tile" in item["Kernel_Name"]:
            item["class"] = "tile_other"
        else:
            item["class"] = "combine_other"
        result.append(item)
    return sorted(
        result,
        key=lambda item: (item["class"], item["Grid_Size_X"], item["Kernel_Name"]),
    )


def main():
    source = WMMA.read_text()
    device = DEVICE.read_text()
    bm, bn, d = 64, 64, 128
    terms = {
        "m_l_float": 2 * bm * 4,
        "Q_uint16": bm * (d + 4) * 2,
        "KV_uint16": bn * (d + 4) * 2,
        "S_float": bm * (bn + 4) * 4,
        "K2_uint16": 32 * (d + 4) * 2,
        "wave_scale_float": bm * 4,
        "flag_bytes": 4,
    }
    current_smem = sum(terms.values())
    new_smem = current_smem - terms["S_float"]
    work_gflop = 5.8766 * 32
    rates = {
        "wmma_tflops": work_gflop / 38.2,
        "flash_opt_tflops": work_gflop / 203.1959,
        "reference_prefill_tflops": work_gflop / 3.5688,
    }
    result = {
        "status": "R92_ZERO_CARD_FILE_READ",
        "source_trace": str(TRACE.relative_to(ROOT)),
        "reference_configs": reference_configs(),
        "source_citation_correction": {
            "path": "mlx/backend/rocm/scaled_dot_product_attention.cpp",
            "call_line": 256,
            "next_line": "#endif",
            "note": "Numbered source at head 7493254; the earlier 257 citation is off by one.",
        },
        "basis_correction": {
            "causal_work_gflop_per_layer_attention": 5.8766,
            "layers": 32,
            "causal_work_gflop_per_pass": work_gflop,
            "rates_tflops": rates,
            "reference_wmma_gap_x": rates["reference_prefill_tflops"]
            / rates["wmma_tflops"],
            "reference_flash_opt_gap_x": rates["reference_prefill_tflops"]
            / rates["flash_opt_tflops"],
            "ceiling_ms_per_pass": 38.2 - 3.5688,
        },
        "launcher": {
            "source": "mlx/backend/rocm/flash_attention_wmma.hip",
            "block_expression": "dim3 block((BM / WT) * d.warp_size());",
            "block_threads_on_traced_rdna": 128,
            "dynamic_smem_formula": terms,
            "dynamic_smem_bytes_d128": current_smem,
            "launch_argument": "grid, block, static_cast<uint32_t>(smem)",
            "device_shared_mem_assignment": "kernel_params.sharedMemBytes = smem_bytes;",
            "hip_func_set_attribute_calls_in_launcher_path": 0,
            "profiler_reconciliation": "WMMA trace rows report LDS_Block_Size=0 and Scratch_Size=288 B while the source requests 60420 B dynamically; the profiler fields are unreliable for these launches and the occupancy story returns.",
            "source_checks": {
                "block_expression_present": "dim3 block((BM / WT) * d.warp_size());"
                in source,
                "smem_expression_present": "int smem = sdpa_flash_wmma_smem(D);"
                in source,
                "shared_mem_assignment_present": "kernel_params.sharedMemBytes = smem_bytes;"
                in device,
            },
        },
        "candidate": {
            "structural_difference": "Register-resident S/P fragments replace the LDS S tile and P conversion; BM/BN, DW, K2 staging, causal banding, and WMMA shape stay fixed.",
            "source_sites": "mlx/backend/rocm/flash_attention_wmma.hip:317-573",
            "removed_S_bytes": terms["S_float"],
            "new_requested_dynamic_smem_bytes": new_smem,
            "V_reuse": "KV_sh is reused for V after the K stage because P no longer occupies KV_sh.",
            "register_planning": {
                "traced_wmma_vgpr": 160,
                "new_P_softmax_floats_per_lane": (bm // 4) * bn / 32,
                "planning_vgpr": 160 + (bm // 4) * bn / 32,
                "vgpr_cap": 256,
                "reserve_vgpr": 256 - (160 + (bm // 4) * bn / 32),
                "basis": "planning arithmetic, not a measured compiler result",
            },
            "discriminating_prediction": "Bit-exact logits, requested LDS=43012 B, VGPR<=256, and WMMA attention GPU time below 19.1 ms/pass in the paired phi4 build; a slower or non-bit-exact result kills this candidate class.",
        },
    }
    (OUT / "r92-analysis.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "reference_configs": len(result["reference_configs"]),
                "dynamic_smem_bytes": current_smem,
                "new_dynamic_smem_bytes": new_smem,
                "rates": rates,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
