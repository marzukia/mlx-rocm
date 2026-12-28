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
w0 = holder.weight[:128]
s0 = holder.scales[:128]
b0 = getattr(holder, "biases", None)
if b0 is not None:
    b0 = b0[:128]
bits = holder.bits
group_size = holder.group_size
mode = getattr(holder, "mode", "affine")
w32 = mx.dequantize(w0, s0, b0, group_size, bits=bits, dtype=mx.float32)
K = w32.shape[-1]
x = mx.arange(K, dtype=mx.float32).reshape((1, 1, K)) * mx.array(
    0.001, dtype=mx.float32
)
mx.eval(x, w32)
variants = {}
variants["q_original"] = mx.quantized_matmul(
    x,
    w0,
    scales=s0,
    biases=b0,
    transpose=True,
    group_size=group_size,
    bits=bits,
    mode=mode,
)
variants["q_f32_scales"] = mx.quantized_matmul(
    x,
    w0,
    scales=s0.astype(mx.float32),
    biases=b0.astype(mx.float32) if b0 is not None else None,
    transpose=True,
    group_size=group_size,
    bits=bits,
    mode=mode,
)
variants["d_f32"] = mx.matmul(x, w32.T)
wbf = mx.dequantize(w0, s0, b0, group_size, bits=bits, dtype=mx.bfloat16).astype(
    mx.float32
)
variants["d_bf16_cast"] = mx.matmul(x, wbf.T)
wdefault = mx.dequantize(w0, s0, b0, group_size, bits=bits).astype(mx.float32)
variants["d_default_cast"] = mx.matmul(x, wdefault.T)
print(
    "WEIGHT_DTYPES",
    {
        "f32": str(w32.dtype),
        "bf16_cast": str(wbf.dtype),
        "default_cast": str(wdefault.dtype),
        "w32_vs_wbf_unequal": int((w32 != wbf).sum()),
    },
    flush=True,
)
mx.eval(*variants.values())
ref = np.array(variants["d_f32"]).astype(np.float32)
for name, value in variants.items():
    a = np.array(value).astype(np.float32)
    diff = np.abs(a - ref)
    print(
        name,
        {
            "max_abs_vs_d_f32": float(diff.max()),
            "mean_abs_vs_d_f32": float(diff.mean()),
            "unequal_vs_d_f32": int(np.count_nonzero(a != ref)),
            "sample": a.reshape(-1)[:4].tolist(),
        },
        flush=True,
    )
print("REFERENCE", ref.reshape(-1)[:12].tolist(), flush=True)
