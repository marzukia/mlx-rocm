#!/usr/bin/env python3
"""No-build R144 axis sweep; one process per flag value."""

import hashlib
import json
import os
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

CASES = [
    {
        "name": "d32",
        "axis": "D",
        "rows": 978,
        "query_heads": 24,
        "kv_heads": 8,
        "head_dim": 32,
    },
    {
        "name": "d64",
        "axis": "D",
        "rows": 978,
        "query_heads": 24,
        "kv_heads": 8,
        "head_dim": 64,
    },
    {
        "name": "d96",
        "axis": "D",
        "rows": 978,
        "query_heads": 24,
        "kv_heads": 8,
        "head_dim": 96,
    },
    {
        "name": "d128",
        "axis": "D",
        "rows": 978,
        "query_heads": 24,
        "kv_heads": 8,
        "head_dim": 128,
    },
    {
        "name": "rows32",
        "axis": "rows",
        "rows": 32,
        "query_heads": 24,
        "kv_heads": 8,
        "head_dim": 128,
    },
    {
        "name": "rows64",
        "axis": "rows",
        "rows": 64,
        "query_heads": 24,
        "kv_heads": 8,
        "head_dim": 128,
    },
    {
        "name": "rows128",
        "axis": "rows",
        "rows": 128,
        "query_heads": 24,
        "kv_heads": 8,
        "head_dim": 128,
    },
    {
        "name": "rows512",
        "axis": "rows",
        "rows": 512,
        "query_heads": 24,
        "kv_heads": 8,
        "head_dim": 128,
    },
    {
        "name": "rows978",
        "axis": "rows",
        "rows": 978,
        "query_heads": 24,
        "kv_heads": 8,
        "head_dim": 128,
    },
    {
        "name": "heads_single",
        "axis": "heads",
        "rows": 128,
        "query_heads": 1,
        "kv_heads": 1,
        "head_dim": 128,
    },
    {
        "name": "heads_grouped",
        "axis": "heads",
        "rows": 128,
        "query_heads": 24,
        "kv_heads": 8,
        "head_dim": 128,
    },
]


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: r144_sweep.py OUTPUT_DIR")
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    expected_md5 = os.environ["R116_EXPECTED_SO_MD5"]
    library = Path(mx.__file__).resolve().parent / "lib" / "libmlx.so"
    wheel_md5 = hashlib.md5(library.read_bytes()).hexdigest()
    if wheel_md5 != expected_md5:
        raise RuntimeError(f"wheel md5 mismatch: {wheel_md5} != {expected_md5}")
    mx.set_default_device(mx.gpu)
    mx.clear_cache()
    flag_value = os.environ.get("MLX_ROCM_RETILE_ATTENTION", "0")
    for case_index, case in enumerate(CASES):
        rows = case["rows"]
        query_heads = case["query_heads"]
        kv_heads = case["kv_heads"]
        head_dim = case["head_dim"]
        rng = np.random.default_rng(9100 + case_index)
        q_np = rng.normal(0.0, 0.1, size=(1, query_heads, rows, head_dim)).astype(
            np.float32
        )
        k_np = rng.normal(0.0, 0.1, size=(1, kv_heads, rows, head_dim)).astype(
            np.float32
        )
        v_np = rng.normal(0.0, 1.0, size=(1, kv_heads, rows, head_dim)).astype(
            np.float32
        )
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
        scale = 1.0 / (head_dim**0.5)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
        mx.eval(out)
        out_float = np.array(mx.astype(out, mx.float32))
        output_path = out_dir / f"{case['name']}.npy"
        np.save(output_path, out_float)
        payload = {
            **case,
            "case_index": case_index,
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
        }
        output_path.with_suffix(".json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n"
        )
        print("R144-SWEEP-ARM " + json.dumps(payload, sort_keys=True), flush=True)
        del q, k, v, q_actual, k_actual, v_actual, out, out_float
        mx.clear_cache()


if __name__ == "__main__":
    main()
