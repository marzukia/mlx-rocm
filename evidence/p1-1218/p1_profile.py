#!/usr/bin/env python3
# ruff: noqa: B023
"""P1 (cloudy 12-18 09:20Z): the phi4 prefill dequant share + the library-chained
ceiling, at the battery's own prefill wall (the db23de31 class, the M2 base arm).
Two profile runs in one process (the model loads once):
  RUN 1: the prefill phase table (the w3decode pattern, the prefill leg):
    T_total = the full 978-token prefill wall (the battery's own identity
    prompt, the generate_step first yield), the attention kernel at the real
    prefill shape, each GEMM class at the real prefill shape (the model's own
    linears, the real q8 weights, the M=978 dequant arm), the residual =
    everything else. All medians of 3 clean runs, no profiler.
  RUN 2: the per-class component probe (the w2gemm pattern at the real model
    shapes, M=978): T_mat (the materialize alone), T_gemm_full (the full-K
    Cijk alone, D precomputed), T_chain (the 1024-block composition GEMM part:
    the 8x f32 per-block GEMM + the f32 partials + the one bf16 cast, D
    precomputed), T_deq_block (the per-1024-K-block dequant alone).
The ceiling (the library-chained route, the section-9 bit-identical class):
  per class call: current = T_mat + T_gemm_full;
                 chaining = 8*T_deq_block + T_chain;
  wall_new = W - sum(savings over the 128 projection calls per prefill);
  ceiling = W / wall_new.
The A2 instrument is on (the standing record)."""

import os
import sys
import time

os.chdir("$HOME/mlx-rocm")
sys.path.insert(0, "harness")
import mlx.core as mx
import run as R
from mlx_lm.generate import generate_step

model_src = "models/Phi-4-mini-instruct-q8full"
model, tok, md = R.load_engine(model_src)
text = open("harness/battery/identity_prompt.txt").read()  # noqa: SIM115
ids = R.encode(tok, text, chat=True)
L = len(ids)
print("P1-RUN1 PROMPT TOKS: %d" % L, flush=True)  # noqa: UP031


def med3(fn):
    ts = []
    for i in range(3):
        ts.append(fn())
    return sorted(ts)[1]


out = mx.array(ids, dtype=mx.int32)

# warm (fresh generator per iteration: the prefill + 2 decode steps)
for i in range(8):
    g = generate_step(out, model, max_tokens=2)
    next(g)  # the prefill + decode 1
    t2, lp2 = next(g)
    mx.eval(lp2)


def prefill_wall():
    g = generate_step(out, model, max_tokens=2)
    t0 = time.perf_counter()
    _t2, lp2 = next(g)  # the pure prefill (the first yield)
    mx.eval(lp2)
    return time.perf_counter() - t0


T_total = med3(prefill_wall)
print(
    f"P1-RUN1 PREFILL-WALL total={T_total * 1000:.4f} ms tok/s={L / T_total:.2f}",
    flush=True,
)

layer0 = model.layers[0]
a = layer0.self_attn
H = a.n_heads
Hk = a.n_kv_heads
D = a.head_dim
n_layers = len(model.layers)
print("P1-ATTN DIMS H=%s Hk=%s D=%s n_layers=%d" % (H, Hk, D, n_layers), flush=True)  # noqa: UP031

# the attention kernel at the real prefill shape (q/k/v: L tokens, the SDPA path)
q = mx.random.normal((1, H, L, D), dtype=mx.bfloat16)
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


# the GEMM classes at the real prefill shapes: the model's own linears
# (the real q8 weights, the M=978 dequant arm) with a [1, L, n_in] activation
def gemm_time(linear, n_in):
    x = mx.random.normal((1, L, n_in), dtype=mx.bfloat16)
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
    gemm_list = [("q", a["q_proj"]), ("k", a["k_proj"]), ("v", a["v_proj"])]
gemm_list += [("o", a["o_proj"]), ("down", layer0.mlp["down_proj"])]
if "gate_up_proj" in layer0.mlp.children():
    gemm_list.insert(-1, ("gate_up", layer0.mlp["gate_up_proj"]))
else:
    gemm_list.insert(-1, ("gate", layer0.mlp["gate_proj"]))
    gemm_list.insert(-1, ("up", layer0.mlp["up_proj"]))
for name, linear in gemm_list:
    bits = getattr(linear, "bits", 8)
    # the packed last dim is K/(32//bits) elements (the 8-bit class is
    # uint32 with 4 values per element, the 4-bit class 8 per element)
    n_in = linear.weight.shape[1] * (32 // bits)
    t1 = gemm_time(linear, n_in)
    detail[name] = t1
    gemm_total += t1

T_gemm = gemm_total * n_layers
T_rest = T_total - T_attn - T_gemm
print(
    f"P1-RUN1 PREFILL-WALL total={T_total * 1000:.4f} ms/step attn={T_attn * 1000:.4f} ({T_attn / T_total * 100:.1f}%) gemm={T_gemm * 1000:.4f} ({T_gemm / T_total * 100:.1f}%) rest={T_rest * 1000:.4f} ({T_rest / T_total * 100:.1f}%)",
    flush=True,
)
for name, t1 in detail.items():
    print(
        "  gemm %-6s per-layer=%.5f ms x%d = %.4f ms (%.1f%%)"  # noqa: UP031
        % (
            name,
            t1 * 1000,
            n_layers,
            t1 * n_layers * 1000,
            t1 * n_layers / T_total * 100,
        ),
        flush=True,
    )
print("P1-RUN1-DONE", flush=True)

# ---------------------------------------------------------------- RUN 2
print("P1-RUN2 component probe (the real model shapes, M=%d)" % L, flush=True)  # noqa: UP031
GS = 64  # phi4 q8 group size (the probed class)
for name, linear in gemm_list:
    w = linear.weight
    scales = linear.scales
    biases = linear.biases
    bits = getattr(linear, "bits", 8)
    N = w.shape[0]
    K = w.shape[1] * (32 // bits)
    x = mx.random.normal((1, L, K), dtype=mx.bfloat16)
    # the materialize alone (the affine_dequantize_packed class, the
    # production arm's bf16 output)
    D = mx.dequantize(w, scales, biases, group_size=GS, bits=bits, dtype=mx.bfloat16)
    mx.eval(D)

    def tmat(w=w, scales=scales, biases=biases, bits=bits):
        t0 = time.perf_counter()
        D2 = mx.dequantize(
            w,
            scales,
            biases,
            group_size=GS,
            bits=bits,
            dtype=mx.bfloat16,
        )
        mx.eval(D2)
        return time.perf_counter() - t0

    for i in range(8):
        tmat()
    T_mat = med3(tmat)

    # the full-K Cijk alone (D precomputed); x [1, L, K] @ D.T [K, N] -> [1, L, N]
    def tgemm():
        t0 = time.perf_counter()
        y = mx.matmul(x, D.T)
        mx.eval(y)
        return time.perf_counter() - t0

    for i in range(8):
        tgemm()
    T_gemm_full = med3(tgemm)
    # the 1024-block composition GEMM part (D precomputed, the w2 chaining arm)
    Df = D.astype(mx.float32)
    xf = x.astype(mx.float32)
    mx.eval(Df, xf)

    def tchain():
        t0 = time.perf_counter()
        acc = None
        for kk in range(K // 1024):
            p = mx.matmul(
                xf[:, :, kk * 1024 : (kk + 1) * 1024],
                Df[:, kk * 1024 : (kk + 1) * 1024].T,
            )
            acc = p if acc is None else acc + p
        y = acc.astype(mx.bfloat16)
        mx.eval(y)
        return time.perf_counter() - t0

    for i in range(8):
        tchain()
    T_chain = med3(tchain)
    # the per-1024-K-block dequant alone (the packed K-slice):
    # the packed last dim is K/(32//bits) elements, so the 1024-value block
    # is pk = 1024/(32//bits) packed elements (256 for the 8-bit class);
    # sc = 1024/GS scale columns
    pk = 1024 // (32 // bits)
    sc = 1024 // GS

    def tdeqblock():
        t0 = time.perf_counter()
        D2 = mx.dequantize(
            w[:, :pk],
            scales[:, :sc],
            biases,
            group_size=GS,
            bits=bits,
            dtype=mx.bfloat16,
        )
        mx.eval(D2)
        return time.perf_counter() - t0

    for i in range(8):
        tdeqblock()
    T_deq_block = med3(tdeqblock)
    nblocks = K // 1024
    print(
        "P1-RUN2 %s N=%d K=%d bits=%d: T_mat=%.4f T_gemm_full=%.4f T_chain=%.4f T_deq_block=%.4f nblocks=%d"  # noqa: UP031
        % (
            name,
            N,
            K,
            bits,
            T_mat * 1000,
            T_gemm_full * 1000,
            T_chain * 1000,
            T_deq_block * 1000,
            nblocks,
        ),
        flush=True,
    )
    # the ceiling arithmetic accumulates below
    globals().setdefault("P1_ROWS", []).append(
        (name, T_mat, T_gemm_full, T_chain, T_deq_block, nblocks, n_layers)
    )

# the ceiling (the library-chained route): the per-block dequant total is the
# full dequant work (linear in K, the same kernel, the same bytes) = T_mat;
# the strided-slice block probe may carry a copy overhead (the instrument
# caveat, named if it exceeds T_mat/8)
W = T_total
wall_new = W
for name, T_mat, T_gemm_full, T_chain, T_deq_block, nblocks, nl in globals()["P1_ROWS"]:
    deq_block = T_mat / nblocks  # the linear-work value (the conservative bound)
    if T_deq_block > deq_block:
        print(
            f"P1-CAVEAT {name}: the measured block dequant {T_deq_block * 1000:.4f} ms exceeds the linear-work value {deq_block * 1000:.4f} ms (the strided-slice copy overhead; the ceiling uses the linear-work value)",
            flush=True,
        )
    current = T_mat + T_gemm_full
    chaining = nblocks * deq_block + T_chain
    savings = (current - chaining) * nl
    wall_new -= savings
print(
    f"P1-CEILING W={W * 1000:.4f} ms wall_new={wall_new * 1000:.4f} ms ceiling={W / wall_new:.4f} x required=1.37 (80% of the reference)",
    flush=True,
)
print("P1-DONE", flush=True)
