#!/usr/bin/env python3
"""R40c file-only instruction/fragment rewrite price and source-count proof."""

import json
import sys
from pathlib import Path

SOURCE_ANCHOR_COMMIT = "9d81a9da7e1d5644b904bc5820bfd442469df01a"


def find_key(value, key):
    if isinstance(value, dict):
        if key in value:
            return value[key]
        for child in value.values():
            found = find_key(child, key)
            if found is not None:
                return found
    elif isinstance(value, list):
        for child in value:
            found = find_key(child, key)
            if found is not None:
                return found
    return None


def main():
    root = Path(sys.argv[1]).resolve()
    our_path = root / "mlx/backend/rocm/flash_attention_wmma.hip"
    ref_path = root / "evidence/p13-1218/reference-source/fattn-mma-f16.cuh"
    phase_path = (
        root / "evidence/p13-1218/r35-unprofiled/run/results/phase-summary.json"
    )
    price_path = root / "evidence/p13-1218/r22-fragment-read/price.json"
    our = our_path.read_text()
    ref = ref_path.read_text()
    our_lines = our.splitlines()
    ref_lines = ref.splitlines()
    assert "for (int d = 0; d < DW_TILES; d++)" in our_lines[498]
    assert "for (int n = 0; n < N_TILES; n++)" in our_lines[504]
    assert "rocwmma::load_matrix_sync(" in our_lines[511]
    assert "rocwmma::mma_sync(s_acc[n], q_frag, k_frag, s_acc[n]);" in our_lines[513]
    assert "for (int r_local = 0; r_local < WT; ++r_local)" in our_lines[551]
    assert "if constexpr (Q_in_reg)" in ref
    assert "load_ldmatrix_swizzled<stride_tile_K>(K_A" in ref
    assert "for (int k0_start =" in ref_lines[590]
    assert "for (int i_KQ_00 =" in ref_lines[607]
    assert "for (int k_KQ_0 =" in ref_lines[610]
    phase = json.loads(phase_path.read_text())
    phase_share = find_key(phase, "S GEMM")
    price = json.loads(price_path.read_text())
    ceiling = price["ruling"]["only_surviving_ceiling_ms"]
    assert abs(phase_share - 40.11003371478663) < 1e-9
    assert abs(ceiling - 19.0711138) < 1e-9

    wt = 16
    block_n = 64
    block_dw = 128
    head_d = 128
    n_tiles = block_n // wt
    dw_tiles = block_dw // wt
    fragment_bytes = wt * wt * 2
    per_wave_mma = dw_tiles * n_tiles
    per_wave_q_loads = dw_tiles
    per_wave_k_loads = dw_tiles * n_tiles
    per_wave_loads = per_wave_q_loads + per_wave_k_loads
    result = {
        "status": "R40C_FILE_READ_NO_CARD_NO_BUILD_NO_GPU",
        "provenance": {
            "source_anchor_commit": SOURCE_ANCHOR_COMMIT,
            "our_source": "mlx/backend/rocm/flash_attention_wmma.hip",
            "reference_source": "evidence/p13-1218/reference-source/fattn-mma-f16.cuh",
            "phase_bank": "evidence/p13-1218/r35-unprofiled/run/results/phase-summary.json",
            "ceiling_bank": "evidence/p13-1218/r22-fragment-read/price.json",
        },
        "graded_shape": {
            "D": head_d,
            "BLOCK_M": 64,
            "BLOCK_N": block_n,
            "BLOCK_DW": block_dw,
            "WT": wt,
            "N_TILES": n_tiles,
            "DW_TILES": dw_tiles,
            "N_DCHUNKS": 1,
            "RDNA_wavefront": 32,
            "waves_per_workgroup": 4,
        },
        "fragment_payload": {
            "bytes_per_16x16_half_fragment": fragment_bytes,
            "note": "Nominal payload only; LDS transaction expansion and padding are not measured.",
        },
        "our_graded_inner_loop": {
            "source_citations": {
                "geometry_constants": "flash_attention_wmma.hip:130-153",
                "enclosing_d_loop": "flash_attention_wmma.hip:499-516",
                "graded_s_gemm_n_loop": "flash_attention_wmma.hip:505-516",
                "q_fragment_load": "flash_attention_wmma.hip:501-503",
                "k_fragment_load": "flash_attention_wmma.hip:512-513",
                "mma_sync": "flash_attention_wmma.hip:514",
                "softmax_row_max_reduction_not_graded_s_gemm": "flash_attention_wmma.hip:523-560; reduction loop starts at 552",
            },
            "enclosing_d_loop_trip_count": dw_tiles,
            "inner_n_loop_trip_count": n_tiles,
            "count_derivation": "8 d-iterations x 1 K load and 1 mma_sync per fixed output tile reproduce 8 K loads and 8 mma_sync calls; 8 d-iterations x 4 n-iterations reproduce 32 per-wave mma_sync calls and 32 K loads, plus 8 actual Q loads = 40 fragment loads.",
            "per_output_tile": {
                "mma_sync_count": dw_tiles,
                "k_fragment_load_count": dw_tiles,
                "q_fragment_loads_touching_tile": dw_tiles,
                "total_fragment_loads_if_shared_q_is_attributed": 2 * dw_tiles,
                "k_lds_payload_bytes": dw_tiles * fragment_bytes,
                "attributed_lds_payload_bytes_with_shared_q": 2
                * dw_tiles
                * fragment_bytes,
            },
            "per_wave_actual": {
                "mma_sync_count": per_wave_mma,
                "q_fragment_load_count": per_wave_q_loads,
                "k_fragment_load_count": per_wave_k_loads,
                "total_fragment_load_count": per_wave_loads,
                "nominal_lds_payload_bytes": per_wave_loads * fragment_bytes,
            },
            "reloads": "Q and K fragments are loaded from LDS inside the K-block loop; s_acc stays in registers. Q is staged once outside the K-block loop, but q_frag is reloaded for every D iteration. K2_sh is comment-only at this record tip; the executable path loads KV_sh on every K-block iteration.",
            "tile_staging_nominal_bytes_per_workgroup": block_n * block_dw * 2,
            "measured_lds_transaction_bytes": "UNPRICED",
        },
        "vendored_reference": {
            "source_citations": {
                "config": "fattn-mma-f16.cuh:174-177",
                "k0_loop": "fattn-mma-f16.cuh:591-603",
                "q_in_reg_loop": "fattn-mma-f16.cuh:606-627",
                "rdna3_tile_declarations": "fattn-mma-f16.cuh:1061-1063",
                "other_amd_tile_declarations": "fattn-mma-f16.cuh:1102-1104",
                "scaling_and_conversion": "fattn-mma-f16.cuh:838-920",
            },
            "loop_trip_counts": {
                "k0_outer": 1,
                "output_tiles": 4,
                "k_slices_per_output_tile": 8,
            },
            "config": "RDNA DKQ=128 DV=128 ncols=64; nthreads=128; nbatch_fa=64; Q_in_reg=true",
            "per_output_tile": {
                "mma_count": dw_tiles,
                "k_fragment_load_count": dw_tiles,
                "q_fragment_loads_in_inner_loop": 0,
                "nominal_k_lds_payload_bytes": dw_tiles * fragment_bytes,
            },
            "per_wave_actual": {
                "mma_count": per_wave_mma,
                "k_fragment_load_count": per_wave_k_loads,
                "q_fragment_loads_in_inner_loop": 0,
                "nominal_k_lds_payload_bytes": per_wave_k_loads * fragment_bytes,
            },
            "note": "Q_B is register-resident across the K loop. Q_B preload count and bytes are outside this score-loop count and remain unpriced. Reference dtype is f16; our dtype is bf16.",
        },
        "price": {
            "member": "Q_FRAGMENT_HOIST_WITH_FROZEN_ACCUMULATION_ORDER",
            "member_price_ms": "UNPRICED",
            "gate_need_ms": 17.80,
            "reference_rate_ceiling_context_ms": ceiling,
            "ceiling_minus_gate_need_arithmetic_ms": round(ceiling - 17.80, 10),
            "price_basis": "REFERENCE_RATE_CEILING_CONTEXT_ONLY",
            "phase_share_percent": phase_share,
            "phase_share_basis": "R35_UNPROFILED_RANKING_ONLY_NOT_USED_IN_PRICE",
            "phase_share_derived_price_ms": "UNPRICED_NO_PAPER_MULTIPLICATION",
            "ceiling_as_saving": False,
            "exactness": "NO_REASSOCIATION; NO_WIDTH_CHANGE; f32 s_acc and existing S_global/softmax path retained; d-then-n MMA order and dtype unchanged.",
            "discriminating_prediction": "A same-wheel capped run with exact pins produces a positive paired wall gain beyond the corrected post-outlier 3x band; any logits delta or a gain inside that band falsifies the member.",
        },
        "p_convert_open_question": {
            "source_citations": {
                "window": "flash_attention_wmma.hip:684-707",
                "conversion_loop": "flash_attention_wmma.hip:692-699",
                "enclosing_half_loop": "flash_attention_wmma.hip:543",
            },
            "loop_trip_counts": {
                "per_thread_conversion_iterations": (64 * 64 + 128 - 1) // 128,
                "graded_non_key128_half_loop": 1,
            },
            "phase_share_ceiling_ms": 2.7291552795767833,
            "byte_traffic_upper_bound_ms": 0.1634372648044693,
            "mismatch_ratio": 16.7,
            "price": "UNPRICED_MECHANISM_CANDIDATES_ONLY",
            "source_window": "flash_attention_wmma.hip:684-707",
            "mechanism_candidates": [
                "scalar f32-to-bf16 conversion issue and latency",
                "S_global reads and KV_sh LDS writes",
                "thread-fence and workgroup visibility synchronization",
                "phase-stamp instrumentation and accumulator sink work",
            ],
            "excluded_from_phase_5": "P@V fragment loads and mma_sync begin after pend(5)/pbegin() at lines 706-707.",
        },
    }
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("analysis.json")
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {"status": result["status"], "price": result["price"]}, sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
