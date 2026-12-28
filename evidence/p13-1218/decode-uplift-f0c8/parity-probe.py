import os
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

repo = Path(os.environ["R70_REPO"])
sys.path.insert(0, str(repo / "harness"))
import f32_logits as F
import run as R

model, tokenizer, model_dir = R.load_engine("<HOME>/models/Phi-4-mini-instruct-q8full")
state = next(iter(F._state.values()))
holder = state["lm_holder"]
w = holder.weight
scales = holder.scales
biases = getattr(holder, "biases", None)
bits = holder.bits
group_size = holder.group_size
mode = getattr(holder, "mode", "affine")
print(
    "METADATA",
    {
        "weight_shape": list(w.shape),
        "weight_dtype": str(w.dtype),
        "scales_dtype": str(scales.dtype),
        "biases_dtype": str(biases.dtype) if biases is not None else None,
        "bits": bits,
        "group_size": group_size,
        "mode": mode,
    },
    flush=True,
)
rows = 128
w = w[:rows]
scales = scales[:rows]
if biases is not None:
    biases = biases[:rows]
w32 = mx.dequantize(w, scales, biases, group_size, bits=bits, dtype=mx.float32)
K = w32.shape[-1]
x = mx.arange(K, dtype=mx.float32).reshape((1, 1, K)) * mx.array(
    0.001, dtype=mx.float32
)
mx.eval(x, w32)
q = mx.quantized_matmul(
    x,
    w,
    scales=scales,
    biases=biases,
    transpose=True,
    group_size=group_size,
    bits=bits,
    mode=mode,
)
d = mx.matmul(x, w32.T)
mx.eval(q, d)
a = np.array(q).astype(np.float32)
b = np.array(d).astype(np.float32)
diff = np.abs(a - b)
print(
    "COMPARE",
    {
        "shape": list(a.shape),
        "q_dtype": str(q.dtype),
        "d_dtype": str(d.dtype),
        "max_abs": float(diff.max()),
        "mean_abs": float(diff.mean()),
        "unequal": int(np.count_nonzero(a != b)),
        "q_argmax": int(a.argmax()),
        "d_argmax": int(b.argmax()),
    },
    flush=True,
)
print(
    "SAMPLES",
    {
        "q": a.reshape(-1)[:12].tolist(),
        "d": b.reshape(-1)[:12].tolist(),
        "diff": diff.reshape(-1)[:12].tolist(),
    },
    flush=True,
)
if biases is not None:
    q32 = mx.quantized_matmul(
        x,
        w,
        scales=scales.astype(mx.float32),
        biases=biases.astype(mx.float32),
        transpose=True,
        group_size=group_size,
        bits=bits,
        mode=mode,
    )
    mx.eval(q32)
    a32 = np.array(q32).astype(np.float32)
    diff32 = np.abs(a32 - b)
    print(
        "F32_SCALES",
        {
            "max_abs": float(diff32.max()),
            "mean_abs": float(diff32.mean()),
            "unequal": int(np.count_nonzero(a32 != b)),
        },
        flush=True,
    )
