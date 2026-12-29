#!/usr/bin/env python3
"""B bank-check (cloudy 12-18 reorder): the FAPHASE attention phase split at
the prefill shape on the CURRENT build (db23de31). The 12-17 xcheck data is
the fa1459c class; the current-build split is not banked -> one probe run.
The FAPHASE mechanism (flash_attention_wmma.hip:152-157, 734-741):
FA_PROFILE=1 -> the dbg buffer (4096 floats, pmode=3), the 10 per-phase
cycles (0 Q+K stage, 1 S GEMM, 2 S store + flush, 3 softmax, 4 rescale,
5 P convert, 6 V stage, 7 O GEMM, 8 block sync, 9 finalize), block
(0,0,0) prints. The section-7 caveat rides on the use: the phase split
(relative) is informative, the absolute is not (the dbg buffer
accumulation is unstable: flat stretches, non-monotonic diffs)."""

import os
import sys
import time

os.environ["FA_PROFILE"] = "1"
os.chdir("$HOME/mlx-rocm")
sys.path.insert(0, "harness")
import mlx.core as mx
import run as R

model_src = "models/Phi-4-mini-instruct-q8full"
model, tok, md = R.load_engine(model_src)
text = open("harness/battery/identity_prompt.txt").read()  # noqa: SIM115
ids = R.encode(tok, text, chat=True)
L = len(ids)
print("FBANK PROMPT TOKS: %d" % L, flush=True)  # noqa: UP031

layer0 = model.layers[0]
a = layer0.self_attn
H, Hk, D = a.n_heads, a.n_kv_heads, a.head_dim
print(f"FBANK ATTN DIMS H={H} Hk={Hk} D={D}", flush=True)

q = mx.random.normal((1, H, L, D), dtype=mx.bfloat16)
k = mx.random.normal((1, Hk, L, D), dtype=mx.bfloat16)
v = mx.random.normal((1, Hk, L, D), dtype=mx.bfloat16)
mx.eval(q, k, v)

# warm (the FA_PROFILE allocation is per launch; 8 warm)
for i in range(8):
    o = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / (D**0.5))
    mx.eval(o)


def attn_wall():
    t0 = time.perf_counter()
    o = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / (D**0.5))
    mx.eval(o)
    return time.perf_counter() - t0


for i in range(8):
    attn_wall()
ts = sorted(attn_wall() for _ in range(3))
print(
    "FBANK ATTN-WALL med3=%.4f ms (the absolute carries the section-7 caveat; the phase split is the datum)"
    % (ts[1] * 1000),
    flush=True,
)
print("FBANK-DONE", flush=True)
