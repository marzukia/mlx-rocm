#!/usr/bin/env python3
"""W2 component measurement (the fair GEMM-structure comparison): the
materialize arm's GEMM (the bf16 full-K Cijk) vs the chaining arm's GEMM
(the 8x f32 1024-block Cijk + the f32 partials + the one bf16 cast), with
the dequant and the casts pre-computed and evaluated (both arms pay the
same zero dequant cost - the steady-state production state, the W1 cache).
3 warm + 3 timed, interleaved."""

import statistics
import sys
import time

import mlx.core as mx

N, K, G = 3072, 8192, 64
M = 978
mx.random.seed(1234)
W = mx.random.normal((N, K), dtype=mx.bfloat16)
x = mx.random.normal((K, M), dtype=mx.bfloat16)
mx.eval(W, x)
q, scales, biases = mx.quantize(W, group_size=G, bits=8)
D = mx.dequantize(q, scales, biases, group_size=G, bits=8)
Df = D.astype(mx.float32)
xf = x.astype(mx.float32)
mx.eval(D, Df, xf)


def materialize_gemm():
    y = mx.matmul(D, x)
    mx.eval(y)
    return y


def chaining_gemm():
    acc = None
    for k in range(K // 1024):
        p = mx.matmul(
            Df[:, k * 1024 : (k + 1) * 1024], xf[k * 1024 : (k + 1) * 1024, :]
        )
        acc = p if acc is None else acc + p
    y = acc.astype(mx.bfloat16)
    mx.eval(y)
    return y


for _ in range(3):
    materialize_gemm()
    chaining_gemm()

tm, tc = [], []
for _ in range(3):
    t0 = time.perf_counter()
    materialize_gemm()
    tm.append(time.perf_counter() - t0)
    t0 = time.perf_counter()
    chaining_gemm()
    tc.append(time.perf_counter() - t0)

print(
    "W2-GEMM-ONLY materialize=%.2f ms chaining=%.2f ms ratio=%.4f"
    % (
        statistics.median(tm) * 1000,
        statistics.median(tc) * 1000,
        statistics.median(tc) / statistics.median(tm),
    ),
    flush=True,
)
print(
    "W2-GEMM-WALLS mat=%s cha=%s"
    % (["%.2f" % (w * 1000) for w in tm], ["%.2f" % (w * 1000) for w in tc]),
    flush=True,
)
print("W2-GEMM-DONE", flush=True)
