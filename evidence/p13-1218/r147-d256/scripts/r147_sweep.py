#!/usr/bin/env python3
import hashlib
import json
import os
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import r70_probe

EXPECTED_MD5 = os.environ["R116_EXPECTED_SO_MD5"]
library = Path(mx.__file__).resolve().parent / "lib" / "libmlx.so"
wheel_md5 = hashlib.md5(library.read_bytes()).hexdigest()
if wheel_md5 != EXPECTED_MD5:
    raise RuntimeError(f"wheel md5 mismatch: {wheel_md5} != {EXPECTED_MD5}")
out_dir = Path(sys.argv[1])
out_dir.mkdir(parents=True, exist_ok=True)
case = {
    "name": "d256",
    "axis": "D",
    "rows": 978,
    "query_heads": 24,
    "kv_heads": 8,
    "head_dim": 256,
    "case_index": 11,
    "rng_seed": 9111,
}
mx.set_default_device(mx.gpu)
mx.clear_cache()
flag_value = os.environ.get("MLX_ROCM_RETILE_ATTENTION", "0")
rng = np.random.default_rng(case["rng_seed"])
q_np = rng.normal(
    0.0, 0.1, size=(1, case["query_heads"], case["rows"], case["head_dim"])
).astype(np.float32)
k_np = rng.normal(
    0.0, 0.1, size=(1, case["kv_heads"], case["rows"], case["head_dim"])
).astype(np.float32)
v_np = rng.normal(
    0.0, 1.0, size=(1, case["kv_heads"], case["rows"], case["head_dim"])
).astype(np.float32)
q = mx.array(q_np, dtype=mx.bfloat16)
k = mx.array(k_np, dtype=mx.bfloat16)
v = mx.array(v_np, dtype=mx.bfloat16)
mx.eval([q, k, v])
q_actual = np.array(mx.astype(q, mx.float32))
k_actual = np.array(mx.astype(k, mx.float32))
v_actual = np.array(mx.astype(v, mx.float32))
input_sha = hashlib.sha256(
    q_actual.tobytes() + k_actual.tobytes() + v_actual.tobytes()
).hexdigest()
before = r70_probe.snapshot()
scale = 1.0 / (case["head_dim"] ** 0.5)
out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
mx.eval(out)
out_float = np.array(mx.astype(out, mx.float32))
after = r70_probe.snapshot()
counter_keys = ("hits", "inserts", "evictions", "cache_peak", "cap", "effective_cap")
route_counters = {}
for key in counter_keys:
    b = before.get(key)
    a = after.get(key)
    route_counters[key] = {
        "before": b,
        "after": a,
        "delta": a - b if b is not None and a is not None else None,
    }
output_path = out_dir / "d256.npy"
np.save(output_path, out_float)
payload = {
    **case,
    "flag": "MLX_ROCM_RETILE_ATTENTION",
    "flag_value": flag_value,
    "wheel_md5": wheel_md5,
    "resolved_library_path": str(library),
    "causal": True,
    "scale": scale,
    "input_shapes": {
        "q": list(q_actual.shape),
        "k": list(k_actual.shape),
        "v": list(v_actual.shape),
    },
    "input_sha256": input_sha,
    "input_digest_scope": "float32 values after bf16 round-trip",
    "output_shape": list(out_float.shape),
    "output_sha256": hashlib.sha256(out_float.tobytes()).hexdigest(),
    "output": str(output_path),
    "route_counters": route_counters,
    "counter_instrument": "r70_probe.snapshot",
    "counter_scope": "dequant_cache_process_counters",
}
output_path.with_suffix(".json").write_text(
    json.dumps(payload, indent=2, sort_keys=True) + "\n"
)
print("R147-SWEEP-ARM " + json.dumps(payload, sort_keys=True), flush=True)
