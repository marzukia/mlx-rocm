#!/usr/bin/env python3
import json
import sys
from pathlib import Path

source = Path(sys.argv[1])
destination = Path(sys.argv[2])
tensors = json.loads(source.read_text())
cap = 8589934592
cache_peak = 8707375104
allocation = 117440512
mlp = next(
    row for row in tensors["largest_tensors"] if "mlp.down_proj.weight" in row["name"]
)
lm_head = next(
    row for row in tensors["largest_tensors"] if row["name"] == "lm_head.weight"
)
tile_elements = 64 * 64
output_tile_bytes = tile_elements * 2
packed_tile_bytes = (tile_elements // 8) * 4
result = {
    "source_header": str(source),
    "cap_decision": {
        "file": "mlx/backend/rocm/quantized/qmm.hip",
        "cap_growth_lines": "991-1000",
        "max_bytes_lines": "1003-1043",
        "allocation_and_eviction_lines": "4212-4336",
        "mistral_effective_cap_bytes": cap,
        "phi4_max_bytes_effective": 3147825152,
        "phi4_effective_cap": 6272581632,
        "mechanism": "dequant_cache_max_bytes initialises from MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES or one quarter of HBM free at first use, with an 8 GiB fallback; dequant_cache_cap_grow raises the effective cap with observed inserts up to the 8 GiB growth bound; dequant_cache_cap_active returns zero after the bound is exceeded unless the env override is set.",
    },
    "measured_over_cap": {
        "cache_bytes_peak": cache_peak,
        "effective_cap": cap,
        "over_cap_bytes": cache_peak - cap,
        "allocation_failure_bytes": allocation,
        "matches_one_mlp_projection_tensor": cache_peak - cap
        == mlp["full_width_bytes"],
        "mlp_projection_full_width_bytes": mlp["full_width_bytes"],
    },
    "tensor_bytes": {
        "packed_file_bytes": tensors["file_bytes"],
        "full_width_bytes_by_dtype": tensors["full_width_bytes_by_dtype"],
        "lm_head_full_width_bytes": lm_head["full_width_bytes"],
    },
    "option_1_hold_fewer_tensors_full_width": {
        "before_bytes": cache_peak,
        "after_bytes": cap,
        "evicted_bytes": cache_peak - cap,
        "note": "Evict one 117440512-byte MLP projection tensor or an equivalent byte set; precision and packed weights are unchanged.",
    },
    "option_2_read_packed_dequantise_in_tiles": {
        "full_width_u32_bytes_if_all_materialised": tensors[
            "full_width_bytes_by_dtype"
        ]["U32"],
        "packed_file_bytes_unchanged": tensors["file_bytes"],
        "tile_geometry": "64x64 elements, matching the banked dense Cijk MT64x64x64 class",
        "packed_input_tile_bytes": packed_tile_bytes,
        "f16_output_tile_bytes": output_tile_bytes,
        "mlp_projection_tiles": mlp["full_width_bytes"] // output_tile_bytes,
        "lm_head_tiles": lm_head["full_width_bytes"] // output_tile_bytes,
        "note": "Each tile reads 2048 packed bytes and produces 8192 F16 bytes; full-width materialisation is not retained.",
    },
}
destination.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
