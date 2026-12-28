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
w = holder.weight[:128]
s = holder.scales[:128]
b = getattr(holder, "biases", None)
if b is not None:
    b = b[:128]
bits = holder.bits
group_size = holder.group_size
mode = getattr(holder, "mode", "affine")
w32 = mx.dequantize(w, s, b, group_size, bits=bits, dtype=mx.float32)
wbf = mx.dequantize(w, s, b, group_size, bits=bits, dtype=mx.bfloat16)
K = w32.shape[-1]
x32 = mx.arange(K, dtype=mx.float32).reshape((1, 1, K)) * mx.array(
    0.001, dtype=mx.float32
)
xbf = x32.astype(mx.bfloat16)
mx.eval(x32, xbf, w32, wbf)
variants = {
    "q_x32_sbf16": mx.quantized_matmul(
        x32,
        w,
        scales=s,
        biases=b,
        transpose=True,
        group_size=group_size,
        bits=bits,
        mode=mode,
    ),
    "q_xbf_sbf16": mx.quantized_matmul(
        xbf,
        w,
        scales=s,
        biases=b,
        transpose=True,
        group_size=group_size,
        bits=bits,
        mode=mode,
    ),
    "q_x32_sf32": mx.quantized_matmul(
        x32,
        w,
        scales=s.astype(mx.float32),
        biases=b.astype(mx.float32),
        transpose=True,
        group_size=group_size,
        bits=bits,
        mode=mode,
    ),
    "q_xbf_sf32": mx.quantized_matmul(
        xbf,
        w,
        scales=s.astype(mx.float32),
        biases=b.astype(mx.float32),
        transpose=True,
        group_size=group_size,
        bits=bits,
        mode=mode,
    ),
    "d_x32_w32": mx.matmul(x32, w32.T),
    "d_x32_wbf": mx.matmul(x32, wbf.T),
    "d_xbf_wbf": mx.matmul(xbf, wbf.T),
    "d_xbf_w32": mx.matmul(xbf, w32.T),
}
mx.eval(*variants.values())
ref = np.array(variants["d_x32_w32"]).astype(np.float32)
print(
    "DTYPES", {name: str(value.dtype) for name, value in variants.items()}, flush=True
)
print(
    "WEIGHT_EQUAL",
    int((w32 != wbf).sum()),
    "X_EQUAL",
    int((x32 != xbf).sum()),
    flush=True,
)
for name, value in variants.items():
    a = np.array(value.astype(mx.float32)).astype(np.float32)
    diff = np.abs(a - ref)
    print(
        name,
        {
            "max_abs_vs_reference": float(diff.max()),
            "mean_abs_vs_reference": float(diff.mean()),
            "unequal_vs_reference": int(np.count_nonzero(a != ref)),
            "sample": a.reshape(-1)[:4].tolist(),
        },
        flush=True,
    )
