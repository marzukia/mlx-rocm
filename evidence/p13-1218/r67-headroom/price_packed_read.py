#!/usr/bin/env python3
"""CPU-only packed-read and tiled-dequantisation pricing."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
current_entries = 219
current_resident_bytes = 13539213312
effective_cap_bytes = 8589934592
r67_target_bytes = 7516192768
r67_resident_bytes = 7432306688
packed_tensor_data_bytes = 4077395968
packed_container_file_bytes = 4077480215
tile_packed_input_bytes = 2048
tile_f16_output_bytes = 8192
mlp_tiles = 14336
lm_head_tiles = 32768
total_tiles = mlp_tiles + lm_head_tiles
result = {
    "status": "ZERO_CARD_CPU_READ_NO_GPU_NO_MODEL_LOAD",
    "source_lines": {
        "cache_entry": "mlx/backend/rocm/quantized/qmm.hip:868-879",
        "full_width_shape_and_allocation": "mlx/backend/rocm/quantized/qmm.hip:4280-4284 and 4324-4325",
        "cache_store": "mlx/backend/rocm/quantized/qmm.hip:4354-4367",
    },
    "current": {
        "entries": current_entries,
        "resident_bytes": current_resident_bytes,
        "effective_cap_bytes": effective_cap_bytes,
        "r67_target_bytes": r67_target_bytes,
        "r67_resident_bytes": r67_resident_bytes,
        "r67_spare_inside_target_bytes": r67_target_bytes - r67_resident_bytes,
    },
    "packed_file": {
        "tensor_data_bytes": packed_tensor_data_bytes,
        "container_file_bytes": packed_container_file_bytes,
        "header_and_length_prefix_bytes": packed_container_file_bytes
        - packed_tensor_data_bytes,
    },
    "tile_geometry": {
        "elements_per_tile": 64 * 64,
        "packed_input_bytes": tile_packed_input_bytes,
        "f16_output_bytes": tile_f16_output_bytes,
        "transient_input_plus_output_bytes": tile_packed_input_bytes
        + tile_f16_output_bytes,
        "mlp_tiles": mlp_tiles,
        "lm_head_tiles": lm_head_tiles,
        "total_tiles": total_tiles,
        "all_tile_packed_input_bytes": total_tiles * tile_packed_input_bytes,
        "all_tile_f16_output_bytes": total_tiles * tile_f16_output_bytes,
    },
    "expected_after": {
        "resident_full_width_cache_bytes": 0,
        "resident_full_width_entries": 0,
        "packed_tensor_data_bytes_unchanged": packed_tensor_data_bytes,
        "note": "The packed weights remain resident; only full-width dequant cache residency is removed. Tile transient bytes are printed separately and are not a claim about the final kernel's buffer count.",
    },
    "discriminating_build_prediction": {
        "name": "PACKED_READ_CLASS_DELETE",
        "prediction": "On mistral, the packed-read build prints zero resident full-width cache entries and zero full-width cache bytes, prints 2048 B packed input and 8192 B F16 output per 64x64 tile, preserves stream and logits checksums, and has zero allocation failures over 2 x 10 reps.",
        "flag_absent_if": "Any full-width resident cache entry or a nonzero full-width cache byte count means the packed-read path did not execute.",
        "operator_question_if": "Any stream or logits checksum move stops the build as an operator question.",
    },
    "scope": {
        "gpu_runs": "NONE",
        "model_loads": "NONE",
        "build": "NOT_BUILT",
        "pr": "NONE",
        "answer_key_change": "NONE",
        "precision_move_in_r67": "NONE",
    },
}
assert result["current"]["r67_spare_inside_target_bytes"] == 83886080
assert result["packed_file"]["header_and_length_prefix_bytes"] == 84247
assert total_tiles == 47104
(ROOT / "packed-read-analysis.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
