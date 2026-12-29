#!/usr/bin/env python3
"""W2 (cloudy order 12-18): the bit-exact chaining measurement, one number,
no build. The section-9 library-chained composition (the library's own
1024-block calls per projection, the f32 partials, the one bf16 cast) vs
the materialize arm (the production dequant arm: the full dequant + the
full-K bf16 GEMM). Same dequant (mx.dequantize, the affine formula), same
GEMM library (mx.matmul) - the only difference is the K-split structure.
Plain functional, 3 warm + 3 timed, interleaved (the 12-17 xcheck
discipline). The gate: the absolutes from the same instrument on both
arms + the probe's bit-identity check kept (the section-9 comparison,
exact: the bf16 full-K output vs the f32 partials cast to bf16, f32 for
the compare - the T=1024=0 claim, in-environment, at both the M=1 GEMV
class (the section-9 control) and the M=978 prefill class (the
production-relevant pair)).
The one number = the chaining wall / the materialize wall at M=978."""

import statistics
import time

import mlx.core as mx
import numpy as np

N, K, G = 3072, 8192, 64
M = 978  # the phi4 prefill M class (the Cijk GEMM dispatch)
mx.random.seed(1234)
W = mx.random.normal((N, K), dtype=mx.bfloat16)
x = mx.random.normal((K, M), dtype=mx.bfloat16)
mx.eval(W, x)
q, scales, biases = mx.quantize(W, group_size=G, bits=8)
mx.eval(q, scales)


def dequant():
    return mx.dequantize(q, scales, biases, group_size=G, bits=8)


def materialize_arm():
    D = dequant()
    y = mx.matmul(D, x)
    mx.eval(y)
    return y


def chaining_f32():
    D = dequant()
    Df = D.astype(mx.float32)
    xf = x.astype(mx.float32)
    acc = None
    for k in range(K // 1024):
        p = mx.matmul(
            Df[:, k * 1024 : (k + 1) * 1024], xf[k * 1024 : (k + 1) * 1024, :]
        )
        acc = p if acc is None else acc + p
    return acc


def chaining_arm():
    y = chaining_f32().astype(mx.bfloat16)
    mx.eval(y)
    return y


def bits(a):
    return np.array(a.astype(mx.float32))


# self-check 1: the section-9 control (the M=1 GEMV class, the banked claim)
xm1 = mx.random.normal((1, K), dtype=mx.bfloat16)
mx.eval(xm1)
oA = mx.matmul(W, xm1[0])
acc1 = None
for t0 in range(0, K, 1024):
    pt = mx.matmul(
        W[:, t0 : t0 + 1024].astype(mx.float32),
        xm1[0, t0 : t0 + 1024].astype(mx.float32),
    )
    acc1 = pt if acc1 is None else acc1 + pt
oB = acc1.astype(mx.bfloat16)
mx.eval(oA, oB)
d1 = int(np.sum(bits(oA) != bits(oB)))
print("W2-SELFCHECK-M1 (the section-9 control) diff=%d/%d" % (d1, N), flush=True)  # noqa: UP031

# self-check 2: the production pair (M=978, the prefill class): the bf16
# full-K output vs the f32 partials cast to bf16
oA2 = mx.matmul(W, x)
acc2 = chaining_f32()
oB2 = acc2.astype(mx.bfloat16)
mx.eval(oA2, oB2)
d2 = int(np.sum(bits(oA2) != bits(oB2)))
print("W2-SELFCHECK-M978 (the production pair) diff=%d/%d" % (d2, N * M), flush=True)  # noqa: UP031

for _ in range(3):
    materialize_arm()
    chaining_arm()

tm, tc = [], []
for _ in range(3):
    t0 = time.perf_counter()
    materialize_arm()
    tm.append(time.perf_counter() - t0)
    t0 = time.perf_counter()
    chaining_arm()
    tc.append(time.perf_counter() - t0)

med_m = statistics.median(tm)
med_c = statistics.median(tc)
print(
    f"W2-RESULT M=978 materialize={med_m * 1000:.1f} ms chaining={med_c * 1000:.1f} ms ratio(chaining/materialize)={med_c / med_m:.4f}",
    flush=True,
)
print(
    "W2-WALLS mat(ms)={} cha(ms)={}".format(
        ["%.1f" % (w * 1000) for w in tm], ["%.1f" % (w * 1000) for w in tc]
    ),
    flush=True,
)
print("W2-DONE", flush=True)
