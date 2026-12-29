import ctypes
import json
import time
from pathlib import Path

OUT = Path("<HOME>/r40z-b-session6")
RESULTS = OUT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
WHEEL = "<HOME>/r40y-acc-target2/mlx/lib/libmlx.so"
wheel_handle = ctypes.CDLL(WHEEL, mode=ctypes.RTLD_GLOBAL)
hip = ctypes.CDLL("libamdhip64.so.7")
hip.hipMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
hip.hipMalloc.restype = ctypes.c_int
hip.hipMemsetAsync.argtypes = [
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_size_t,
    ctypes.c_void_p,
]
hip.hipMemsetAsync.restype = ctypes.c_int
hip.hipMemcpyAsync.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_void_p,
]
hip.hipMemcpyAsync.restype = ctypes.c_int
hip.hipMemcpy.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
]
hip.hipMemcpy.restype = ctypes.c_int
hip.hipStreamSynchronize.argtypes = [ctypes.c_void_p]
hip.hipStreamSynchronize.restype = ctypes.c_int
hip.hipFree.argtypes = [ctypes.c_void_p]
hip.hipFree.restype = ctypes.c_int
hip.hipGetErrorString.argtypes = [ctypes.c_int]
hip.hipGetErrorString.restype = ctypes.c_char_p


def check(rc, label):
    if rc != 0:
        raise RuntimeError(
            f"{label}: rc={rc} message={hip.hipGetErrorString(rc).decode()}"
        )


elements = (2 * 1024**3) // 4
array_bytes = elements * 4
transferred_bytes = 2 * array_bytes
src = ctypes.c_void_p()
dst = ctypes.c_void_p()
check(hip.hipMalloc(ctypes.byref(src), array_bytes), "hipMalloc(src)")
check(hip.hipMalloc(ctypes.byref(dst), array_bytes), "hipMalloc(dst)")
check(hip.hipMemsetAsync(src, 1, array_bytes, None), "hipMemsetAsync(src)")
check(hip.hipMemsetAsync(dst, 0, array_bytes, None), "hipMemsetAsync(dst)")
check(hip.hipStreamSynchronize(None), "setup_sync")
host = (ctypes.c_ubyte * 16)()
start_ns = time.perf_counter_ns()
check(hip.hipMemcpyAsync(dst, src, array_bytes, 3, None), "hipMemcpyAsync")
check(hip.hipStreamSynchronize(None), "copy_sync")
check(hip.hipMemcpy(host, dst, 16, 2), "host_readback")
done_ns = time.perf_counter_ns()
copy_verified = all(value == 1 for value in host)
check(hip.hipMemsetAsync(src, 2, array_bytes, None), "source_mutation")
check(hip.hipStreamSynchronize(None), "mutation_sync")
after_dst = (ctypes.c_ubyte * 16)()
after_src = (ctypes.c_ubyte * 16)()
check(hip.hipMemcpy(after_dst, dst, 16, 2), "destination_after_mutation")
check(hip.hipMemcpy(after_src, src, 16, 2), "source_after_mutation")
copy_verified = (
    copy_verified
    and all(value == 1 for value in after_dst)
    and all(value == 2 for value in after_src)
)
wall_s = (done_ns - start_ns) / 1e9
bandwidth = transferred_bytes / wall_s if wall_s > 0 else 0.0
layers = 32
hidden = 3072
query_heads = 24
kv_heads = 8
d = 128
sequence = 978
block_m = 64
avg_key_blocks = 8
row_tiles = (sequence + block_m - 1) // block_m
weight_elements = (
    hidden * query_heads * d + 2 * hidden * kv_heads * d + hidden * query_heads * d
)
weight_bytes = weight_elements * 2 * layers
kv_tile_bytes = 2 * (block_m * d * 2)
blocks_per_call = query_heads * row_tiles
kv_bytes = kv_tile_bytes * avg_key_blocks * blocks_per_call * layers
query_bytes = query_heads * sequence * d * 2 * layers
output_bytes = query_bytes
floor_bytes = weight_bytes + kv_bytes + query_bytes + output_bytes
reference_rate = 1790000000000
floor_ms = floor_bytes / reference_rate * 1000
packed_weight_bytes = weight_elements * layers
packed_floor_bytes = packed_weight_bytes + kv_bytes + query_bytes + output_bytes
result = {
    "status": "PASS" if wall_s > 0 and copy_verified else "FAIL",
    "wheel_md5": "2b522f6e106cea5048dfedd5ddbd97c8",
    "wheel_loaded": True,
    "vehicle": "HIP_device_to_device_memcpy_async_with_host_readback",
    "profiler": "NONE",
    "copy_verified": copy_verified,
    "population": "single_contiguous_copy",
    "array_bytes": array_bytes,
    "transferred_bytes_read_plus_write": transferred_bytes,
    "start_perf_counter_ns": start_ns,
    "done_perf_counter_ns": done_ns,
    "wall_s": wall_s,
    "achieved_bandwidth_B_per_s": bandwidth,
    "reference_card_rate_B_per_s": reference_rate,
    "attention_floor": {
        "scope": "full_32_layer_prefill_pass",
        "shape": "q=1x24x978x128 k/v=1x8x978x128 causal=true",
        "assumptions": "Q/K/V/O full-width BF16 weights read once per layer; BF16 Q/K/V/O activations; causal average 8 key blocks per 64-row tile; no attention-matrix materialization; no profiler overhead; K/V tile=64x128; 16 row tiles; 24 query heads; 32 layers",
        "weight_elements_per_layer": weight_elements,
        "weight_bytes_full_width_BF16": weight_bytes,
        "kv_tile_bytes_K_plus_V_BF16": kv_tile_bytes,
        "avg_key_blocks": avg_key_blocks,
        "row_tiles": row_tiles,
        "blocks_per_call": blocks_per_call,
        "kv_read_bytes_causal_average": kv_bytes,
        "query_read_bytes": query_bytes,
        "output_write_bytes": output_bytes,
        "minimum_bytes": floor_bytes,
        "floor_ms_at_reference_1.79_TB_s": floor_ms,
        "packed_q8_weight_alternative_bytes": packed_weight_bytes,
        "packed_q8_total_alternative_bytes": packed_floor_bytes,
        "packed_q8_floor_ms_at_reference_1.79_TB_s": packed_floor_bytes
        / reference_rate
        * 1000,
    },
}
(RESULTS / "copy.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
print(
    "R40Z-B-COPY "
    + json.dumps(
        {
            k: result[k]
            for k in (
                "status",
                "wheel_md5",
                "wheel_loaded",
                "vehicle",
                "profiler",
                "copy_verified",
                "population",
                "array_bytes",
                "transferred_bytes_read_plus_write",
                "wall_s",
                "achieved_bandwidth_B_per_s",
                "reference_card_rate_B_per_s",
            )
        },
        sort_keys=True,
    ),
    flush=True,
)
print(
    "R40Z-B-ATTENTION_FLOOR " + json.dumps(result["attention_floor"], sort_keys=True),
    flush=True,
)
check(hip.hipFree(src), "hipFree(src)")
check(hip.hipFree(dst), "hipFree(dst)")
