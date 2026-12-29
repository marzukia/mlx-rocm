#!/usr/bin/env python3
import json
import sys
from pathlib import Path

output = Path(sys.argv[1])
current_blocks = 24 * 16
current_threads_per_block = 128
current_threads_per_launch = 3072 * 16
new_blocks = 24 * 31
new_threads_per_block = 64
new_threads_per_launch = new_blocks * new_threads_per_block
class_total = 38.83
median_launch = 1.217765
result = {
    "source_trace": "evidence/p13-1218/r55-phi4/profile/phi4-mini/trace/1962780_kernel_trace.csv",
    "grid_mapping_correction": {
        "host_grid_xyz": [24, 16, 1],
        "block_dim_xyz": [128, 1, 1],
        "actual_blocks_per_launch": current_blocks,
        "actual_threads_per_launch": current_threads_per_launch,
        "trace_grid_size_xyz": [3072, 16, 1],
        "explanation": "The host launches grid (H=24, ceil(qL/64)=16, B=1) with blockDim.x=(64/16)*32=128. The profiler Grid_Size_X=3072 is 24*128 total threads along X, not 3072 blocks. Dividing Grid_Size_X by Workgroup_Size_X gives the actual block count.",
        "dense_block_mapping": [
            {"trace_grid_x": 98304, "actual_blocks": 768, "threads_per_launch": 98304},
            {
                "trace_grid_x": 163840,
                "actual_blocks": 1280,
                "threads_per_launch": 163840,
            },
            {
                "trace_grid_x": 524288,
                "actual_blocks": 4096,
                "threads_per_launch": 524288,
            },
        ],
    },
    "load_pattern": {
        "file": "mlx/backend/rocm/flash_attention_wmma.hip",
        "load_tile_lines": "54-111",
        "vector_path": "When cols, row_stride, source alignment, and LDS stride are multiples of four, each lane loads a uint2 (8 bytes, four bf16 elements) at src_base[r*row_stride+cg*4] into dst[r*STRIDE+cg*4]; rows are distributed by tid/groups and columns by tid%groups.",
        "scalar_fallback": "If a precondition fails, idx=i*nthreads+tid, r=idx/cols, c=idx%cols gives a scalar row-major strided load.",
        "fragment_reads": "K/V tiles are staged into KV_sh with load_tile and consumed by rocwmma::load_matrix_sync; see kernel lines 272-305 and 501-573.",
    },
    "lds": {
        "trace_attention_lds_block_size": 0,
        "dense_cijk_lds_block_size": 25600,
        "wmma_d128_dynamic_bytes": 60420,
        "reason": "kernel_sdpa_flash_wmma declares extern __shared__ char smem[] at line 180. The host computes sdpa_flash_wmma_smem(D) and passes it as dynamic shared-memory bytes at lines 750-752; device.cpp assigns kernel_params.sharedMemBytes=smem_bytes at line 569. The profiler static LDS_Block_Size field is therefore zero even though the D=128 dynamic layout is 60420 bytes. Dense Cijk reports its library-managed 25600-byte staging separately.",
        "dynamic_layout_formula": "2*64*4 + 64*(128+4)*2 + 64*(128+4)*2 + 64*(64+4)*4 + 32*(128+4)*2 + 64*4 + 4 = 60420 bytes",
    },
    "vgpr_occupancy": {
        "attention_vgpr": 160,
        "dense_vgpr": 256,
        "attention_registers_per_128_thread_block": 160 * 128,
        "dense_registers_per_128_thread_block": 256 * 128,
        "dense_to_attention_resident_block_ratio": (160 * 128) / (256 * 128),
        "note": "At equal register-file capacity, the dense family can residency at most 62.5% as many blocks as the attention kernel before LDS limits; the dense block uses 12288 more registers.",
    },
    "structural_change": {
        "name": "BM=32 M-tile split",
        "current_blocks_per_launch": current_blocks,
        "new_blocks_per_launch": new_blocks,
        "block_ratio": new_blocks / current_blocks,
        "current_threads_per_block": current_threads_per_block,
        "new_threads_per_block": new_threads_per_block,
        "current_threads_per_launch": current_threads_per_launch,
        "new_threads_per_launch": new_threads_per_launch,
        "predicted_attention_class_ms_per_step": class_total
        * current_blocks
        / new_blocks,
        "predicted_median_launch_ms": median_launch * current_blocks / new_blocks,
        "hard_bound_ms_per_step": class_total,
        "rate_gap": "92.9 / 4.85 = 19.154639175257734x",
        "falsification": "The block-splitting hypothesis is falsified if the next candidate attention class total exceeds 38.83 ms/step or its median launch does not fall below 1.217765 ms. A result above the predicted 20.04 ms/step but below 38.83 ms/step is partial scaling, not a full win.",
        "scope": "No precision move and no FLOP reduction; the 19x rate gap is a bound, not a traffic x3 claim. The R62 194.0596895 ms/step prediction is historical and superseded by this R64 bound.",
    },
}
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result["structural_change"], indent=2))
