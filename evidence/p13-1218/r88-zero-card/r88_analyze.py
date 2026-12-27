#!/usr/bin/env python3
"""Reproduce the R88 zero-card arithmetic from the preserved R87 traces."""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT.parents[3]
R87 = REPO / "evidence/p13-1218/r87-attempt1"


def trace_rows(leg):
    paths = sorted((R87 / f"trace-{leg}").rglob("*_kernel_trace.csv"))
    if len(paths) != 1:
        raise RuntimeError(f"{leg}: expected one trace, found {len(paths)}")
    with paths[0].open(errors="replace", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("Kind") == "KERNEL_DISPATCH":
                yield row


def group(leg, predicate):
    launches = 0
    gpu_ms = 0.0
    vgpr = set()
    lds = set()
    workgroup = set()
    for row in trace_rows(leg):
        name = row.get("Kernel_Name", "")
        if not predicate(name):
            continue
        launches += 1
        gpu_ms += (int(row["End_Timestamp"]) - int(row["Start_Timestamp"])) / 1e6
        vgpr.add(row.get("VGPR_Count", ""))
        lds.add(row.get("LDS_Block_Size", ""))
        workgroup.add(
            "x".join(
                row.get(key, "")
                for key in ("Workgroup_Size_X", "Workgroup_Size_Y", "Workgroup_Size_Z")
            )
        )
    return {
        "launches": launches,
        "gpu_ms_total": gpu_ms,
        "vgpr": sorted(vgpr),
        "lds_block_size": sorted(lds),
        "workgroup": sorted(workgroup),
    }


def main():
    fix_prefill = group("fix", lambda name: "kernel_sdpa_flash_wmma" in name)
    fix_decode = group("fix", lambda name: "kernel_sdpav_1pass" in name)
    fix_matrix = group("fix", lambda name: "Cijk_" in name)
    ref_attention = group(
        "reference",
        lambda name: "flash_attn_ext_f16" in name or "flash_attn_tile" in name,
    )
    ref_matrix = group("reference", lambda name: "mul_mat" in name)
    flops_per_layer = 2 * 2 * 977 * 977 * 128 * 24
    flops_tflops = flops_per_layer / 10**12
    work_per_pass_tflops = 0.3636
    fix_rate = work_per_pass_tflops / (41.72 / 1000)
    reference_rate = work_per_pass_tflops / (9.45 / 1000)
    half_work_tflops = work_per_pass_tflops / 2
    fix_half_rate = half_work_tflops / (41.72 / 1000)
    reference_half_rate = half_work_tflops / (9.45 / 1000)
    gap_ratio = reference_rate / fix_rate
    superseded_fix_rate = flops_tflops / (1.3421 / 1000)
    superseded_reference_rate = flops_tflops / (0.134 / 1000)
    lds_formula = (
        2 * 64 * 4
        + 64 * 132 * 2
        + 64 * 132 * 2
        + 64 * 68 * 4
        + 32 * 132 * 2
        + 64 * 4
        + 4
    )
    payload = {
        "status": "R88_ZERO_CARD_FILE_READ",
        "source_basis": {
            "fix_repo_head": "8f68671939cc51b19cc868ba5c9e446c1154cfc8",
            "fix_wheel_md5": "6552c32444b5a7a4edced958511af1e9",
            "trace_bank": "evidence/p13-1218/r87-attempt1/",
            "card_runs": 0,
            "builds": 0,
        },
        "flop_formula": {
            "expression": "2 * 2 * 977 * 977 * 128 * 24",
            "flops_per_layer": flops_per_layer,
            "tflops_per_layer": flops_tflops,
            "heads": 24,
            "sequence": 977,
            "head_dim": 128,
        },
        "rate_arithmetic": {
            "ruler": "per-pass like-for-like; cross-implementation per-launch rates are invalid",
            "work_per_pass_tflops": work_per_pass_tflops,
            "work_formula": "0.011729252352 * 31 = 0.363606822912, rounded to Cloudy's 0.3636",
            "fix_attention_ms_per_pass": 41.72,
            "fix_tflops_per_s": fix_rate,
            "reference_attention_ms_per_pass": 9.45,
            "reference_tflops_per_s": reference_rate,
            "gap_ratio": gap_ratio,
            "causal_mask_half_work": {
                "work_per_pass_tflops": half_work_tflops,
                "fix_tflops_per_s": fix_half_rate,
                "reference_tflops_per_s": reference_half_rate,
                "gap_ratio": gap_ratio,
            },
            "superseded_per_launch_comparison": {
                "fix_ms_per_launch": 1.3421,
                "fix_tflops_per_s": superseded_fix_rate,
                "reference_ms_per_launch": 0.134,
                "reference_tflops_per_s": superseded_reference_rate,
            },
            "caveat": "Per-pass kernel-time rates, not an end-to-end wall or percentage; wall savings require serialisation.",
        },
        "tracked_csv": {
            "fix_prefill_attention": {
                **fix_prefill,
                "passes": 12,
                "gpu_ms_per_pass": fix_prefill["gpu_ms_total"] / 12,
            },
            "fix_decode_attention": {
                **fix_decode,
                "passes": 12,
                "gpu_ms_per_pass": fix_decode["gpu_ms_total"] / 12,
            },
            "fix_matrix_cijk": {
                **fix_matrix,
                "passes": 12,
                "gpu_ms_per_pass": fix_matrix["gpu_ms_total"] / 12,
            },
            "reference_attention": {
                **ref_attention,
                "passes": 10,
                "gpu_ms_per_pass": ref_attention["gpu_ms_total"] / 10,
            },
            "reference_matrix_all_mul_mat": {
                **ref_matrix,
                "passes": 10,
                "gpu_ms_per_pass": ref_matrix["gpu_ms_total"] / 10,
            },
        },
        "cloudy_ruling_figures": {
            "fix_prefill_attention_ms_per_pass": 41.72,
            "reference_attention_ms_per_pass": 9.45,
            "prize_ceiling_ms": 32.27,
            "gate_requirement_ms": 21.95,
            "reference_vgpr_reported": [24, 256],
            "reference_lds_5632_launches": 64,
        },
        "source_lines": [
            "mlx/backend/rocm/scaled_dot_product_attention.cpp:204-217",
            "mlx/backend/rocm/scaled_dot_product_attention.cpp:246-268",
            "mlx/backend/rocm/flash_attention_wmma.hip:106-150",
            "mlx/backend/rocm/flash_attention_wmma.hip:172-190",
            "mlx/backend/rocm/flash_attention_wmma.hip:250-305",
            "mlx/backend/rocm/flash_attention_wmma.hip:513-575",
            "mlx/backend/rocm/flash_attention_wmma.hip:663-675",
            "mlx/backend/rocm/flash_attention_wmma.hip:713-753",
            "mlx/backend/rocm/scaled_dot_product_attention.hip:68-115",
            "mlx/backend/rocm/scaled_dot_product_attention.hip:227-260",
            "mlx/backend/rocm/scaled_dot_product_attention.hip:317-336",
        ],
        "mechanisms_considered": [
            "tile/accumulate width: BM=BN=64, DW=128, f32 accumulators, and the resulting register/LDS pressure",
            "head/sequence decomposition plus KV layout staging: grid decomposition, workgroup shape, K2 prefetch, and S/V staging",
        ],
        "selected_mechanism": "head/sequence decomposition plus KV layout staging",
        "mechanism_status": "LEAD_NOT_FINDING; no datum yet separates it from tile/accumulate width",
        "budget_arithmetic": {
            "device_model": "gfx1201; 32 CUs; warp=32; 65536 B LDS from the banked device line; 65536 registers is an illustrative assumption, not a hardware query",
            "fix_wmma": {
                "threads": 128,
                "vgpr": 160,
                "registers_per_block": 20480,
                "register_limited_blocks": 3,
                "dynamic_lds_bytes": lds_formula,
                "lds_limited_blocks": 1,
                "binding": "LDS",
            },
            "fix_dense_cijk": {
                "threads": 128,
                "vgpr": 256,
                "registers_per_block": 32768,
                "register_limited_blocks": 2,
                "trace_lds_bytes": 25600,
                "lds_limited_blocks": 2,
            },
            "reference_flash_attn_tile_exact_csv": {
                "threads": 64,
                "vgpr": 128,
                "registers_per_block": 8192,
                "register_limited_blocks": 8,
                "trace_lds_bytes": 5632,
                "lds_limited_blocks": 11,
                "binding": "registers",
            },
            "reference_flash_attn_ext_f16_exact_csv": {
                "threads": 128,
                "vgpr": 256,
                "registers_per_block": 32768,
                "register_limited_blocks": 2,
                "trace_lds_bytes": 0,
                "dynamic_lds": "unknown; trace zero is not a footprint",
            },
            "compact_candidate": {
                "expression": "60420 - 8448 - 17408 - 1024 - 772",
                "lds_bytes": 32768,
                "two_lds_blocks_bytes": 65536,
                "two_block_register_condition": "final VGPR <= 256 at 128 threads",
            },
            "caveat": "Budget calculations, not measured occupancy.",
        },
        "prediction": "A compact-KV candidate that preserves BM=BN=64, DW=128, f32 accumulators, GQA, and causal semantics will reduce dynamic LDS to at most 32768 B and raise prefill attention rate above the FIX 8.7152444871 TFLOP/s per-pass class with bit-exact outputs; failure of that prediction leaves tile/accumulate width or another defect as the dominant cause.",
        "cheapest_test": {
            "form": "No-build existing-wheel paired phi4-mini A/B with MLX_SDPA_NO_WMMA unset and =1; 10 reps; cold excluded; profiler gate before analysis; identity digests required",
            "card_minutes": 1,
            "scope": "Dispatch necessity only; not proof of the compact-KV candidate.",
        },
        "proposed_candidate_test_after_ruling": {
            "form": "One compact-KV build plus one same-session paired phi4-mini run with the same gates",
            "card_minutes": 4,
            "basis": "R79 179 s build plus R83 22 s session = 201 s, rounded up to 240 s",
        },
        "r89_ordered": True,
        "r90_contingent": True,
        "no_build_until_cloudy_rules": True,
    }
    (ROOT / "r88-analysis.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "status": payload["status"],
                "fix_rate": fix_rate,
                "reference_rate": reference_rate,
                "lds_formula": lds_formula,
                "fix_prefill_launches": fix_prefill["launches"],
                "reference_attention_launches": ref_attention["launches"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
