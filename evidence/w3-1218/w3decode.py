#!/usr/bin/env python3
"""W3 (cloudy order 12-18): the decode phase table, phi4. The deficit leg
(0/7 faces at bar on decode, best 78.9%): one decode phase table, the same
instrument discipline as the prefill one (the 12-17 xcheck pattern):
functional measurement, the full decode step wall (a pure decode step: the
generate_step second yield, the prefill excluded from the timed region),
the attention kernel at the real decode shape, each GEMM class at the real
layer shapes (the model's own linears, the real q8 weights, the M=1 qmv
class), the residual = everything else (norms, rope, kv-cache update,
softmax, copies, elementwise). All medians of 3 clean runs, no profiler.
The probe total vs the battery decode wall (the offset named, the 12-17
discipline)."""

import os
import sys
import time

os.chdir("$HOME/mlx-rocm")
sys.path.insert(0, "harness")
import mlx.core as mx
import numpy as np
import run as R
from mlx_lm.generate import generate_step

model_src = "models/Phi-4-mini-instruct-q8full"
model, tok, md = R.load_engine(model_src)
text = open("harness/battery/identity_prompt.txt").read()
ids = R.encode(tok, text, chat=True)
L = len(ids)
print("PROMPT TOKS: %d" % L, flush=True)


def med3(fn):
    ts = []
    for i in range(3):
        ts.append(fn())
    return sorted(ts)[1]


out = mx.array(ids, dtype=mx.int32)

# warm (fresh generator per iteration: the prefill + 2 decode steps)
for i in range(8):
    g = generate_step(out, model, max_tokens=2)
    next(g)
    t2, lp2 = next(g)
    mx.eval(lp2)


def decode_step():
    g = generate_step(out, model, max_tokens=2)
    next(g)  # the prefill + decode 1, outside the timed region
    t0 = time.perf_counter()
    t2, lp2 = next(g)  # the pure decode step (the 980-context step)
    mx.eval(lp2)
    return time.perf_counter() - t0


T_total = med3(decode_step)

layer0 = model.layers[0]
a = layer0.self_attn
H = a.n_heads
Hk = a.n_kv_heads
D = a.head_dim
n_layers = len(model.layers)
print("ATTN DIMS H=%s Hk=%s D=%s n_layers=%d" % (H, Hk, D, n_layers), flush=True)

# the attention kernel at the real decode shape (q: 1 token, k/v: the full
# context, the GQA decode path)
q = mx.random.normal((1, H, 1, D), dtype=mx.bfloat16)
k = mx.random.normal((1, Hk, L, D), dtype=mx.bfloat16)
v = mx.random.normal((1, Hk, L, D), dtype=mx.bfloat16)
mx.eval(q, k, v)


def attn_wall():
    t0 = time.perf_counter()
    o = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / (D**0.5))
    mx.eval(o)
    return time.perf_counter() - t0


for i in range(8):
    attn_wall()
T_attn1 = med3(attn_wall)
T_attn = T_attn1 * n_layers


# the GEMM classes at the real decode shapes: the model's own linears
# (the real q8 weights, the M=1 qmv class) with a [1, 1, n_in] activation
def gemm_time(linear, n_in):
    x = mx.random.normal((1, 1, n_in), dtype=mx.bfloat16)
    mx.eval(x)

    def f():
        t0 = time.perf_counter()
        for i in range(n_layers):
            y = linear(x)
            mx.eval(y)
        return time.perf_counter() - t0

    for i in range(8):
        f()
    return med3(f) / n_layers


gemm_total = 0.0
detail = {}
if "qkv_proj" in a.children():
    gemm_list = [("qkv", a["qkv_proj"])]
else:
    gemm_list = [("qkv", a["q_proj"])]
gemm_list += [("o", a["o_proj"]), ("down", layer0.mlp["down_proj"])]
if "gate_up_proj" in layer0.mlp.children():
    gemm_list.insert(-1, ("gate_up", layer0.mlp["gate_up_proj"]))
else:
    gemm_list.insert(-1, ("gate", layer0.mlp["gate_proj"]))
    gemm_list.insert(-1, ("up", layer0.mlp["up_proj"]))
for name, linear in gemm_list:
    bits = getattr(linear, "bits", 8)
    n_in = linear.weight.shape[1] * (32 // bits)
    t1 = gemm_time(linear, n_in)
    detail[name] = t1
    gemm_total += t1

T_gemm = gemm_total * n_layers
T_rest = T_total - T_attn - T_gemm
print(
    "DECODE-WALL total=%.4f ms/step attn=%.4f (%.1f%%) gemm=%.4f (%.1f%%) rest=%.4f (%.1f%%) tok/s=%.2f"
    % (
        T_total * 1000,
        T_attn * 1000,
        T_attn / T_total * 100,
        T_gemm * 1000,
        T_gemm / T_total * 100,
        T_rest * 1000,
        T_rest / T_total * 100,
        1.0 / T_total,
    ),
    flush=True,
)
for name, t1 in detail.items():
    print(
        "  gemm %-6s per-layer=%.5f ms x%d = %.4f ms (%.1f%%)"
        % (
            name,
            t1 * 1000,
            n_layers,
            t1 * n_layers * 1000,
            t1 * n_layers / T_total * 100,
        ),
        flush=True,
    )
print(
    "ATTN per-layer=%.5f ms x%d = %.4f ms" % (T_attn1 * 1000, n_layers, T_attn * 1000),
    flush=True,
)
print("DECODE-PHASE-TABLE-DONE", flush=True)
