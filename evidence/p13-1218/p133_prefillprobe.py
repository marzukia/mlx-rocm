#!/usr/bin/env python3
"""P13.3 (cloudy P13.2 status ruling, filling the GPU while the build
loops): the P13.1 shape-probe protocol at the PREFILL shapes
(M=975 rows, the battery prompt class) for the small-op classes -
the norms, rope, the adds, the gated multiply (silu+mul), the kv
writes.

What it decides: our banked prefill table says the "rest" bucket is
110.9 ms of a 216.7 ms step. If at prefill shapes those classes
still cost 5-10 us per call, then the 453 calls cannot explain
110.9 ms and the prefill rest is EXECUTION-dominated (a different
lever - kernel efficiency); if the per-call cost at prefill shapes
is much larger, the prefill rest is launch and count driven, and
the fusion leg moves the reading half too.

PROTOCOL (the P13.1 arm, same tensor per class, med3, 3 point
counts N = 4/16/64, the wall = the eval of the pre-built chain, the
slope fit + the residuals printed):
  - the norms: the RMSNorm over [1, 975, 3072]
  - rope: the [1, 975, 24, 128] (q) and the [1, 975, 8, 128] (k)
    calls
  - the adds: the [1, 975, 3072] residual class
  - the gated multiply: the silu+mul at [1, 975, 8192]
  - the kv writes: the 256-block slice-assignment into the
    pre-allocated [1, 8, 256, 128] bf16 cache (the real prefill
    write unit: the 975-row prompt in the 256-step blocks)
"""

import os
import time

os.chdir(os.path.expanduser("~/mlx-rocm"))
import mlx.core as mx
from mlx.nn import RMSNorm, silu

H, I, L = 3072, 8192, 975
NKV, D, BLOCK = 8, 128, 256
norm = RMSNorm(H, eps=1e-5)


def chain(fn, N, init):
    y = init
    for j in range(N):
        y = fn(y)
    t0 = time.perf_counter()
    mx.eval(y)
    return (time.perf_counter() - t0) * 1000.0  # ms


kv_buf = mx.zeros((1, NKV, BLOCK, D), dtype=mx.bfloat16)
kv_x = mx.ones(
    (1, NKV, BLOCK, D), dtype=mx.bfloat16
)  # the 256-block write unit (the cache layout [B, H, L, D])

CLASSES = (
    ("norm_prefill_%dx%d" % (L, H), lambda y: norm(y), mx.ones((1, L, H))),  # noqa: UP031
    (
        "rope_q_prefill_%dx%dx%d" % (L, 24, D),  # noqa: UP031
        lambda y: mx.fast.rope(
            y, D, traditional=False, base=10000.0, scale=1.0, offset=0
        ),
        mx.ones((1, L, 24, D)),
    ),
    (
        "rope_k_prefill_%dx%dx%d" % (L, NKV, D),  # noqa: UP031
        lambda y: mx.fast.rope(
            y, D, traditional=False, base=10000.0, scale=1.0, offset=0
        ),
        mx.ones((1, L, NKV, D)),
    ),
    ("add_prefill_%dx%d" % (L, H), lambda y: y + 1.0, mx.ones((1, L, H))),  # noqa: UP031
    ("silu_mul_prefill_%dx%d" % (L, I), lambda y: silu(y) * y, mx.ones((1, L, I))),  # noqa: UP031
)

# the warm (the kernel cache for each class)
for name, fn, init in CLASSES:
    y = init
    for j in range(64):
        y = fn(y)
    mx.eval(y)
for j in range(64):
    kv_buf[...] = kv_x
mx.eval(kv_buf)

NS = (4, 16, 64)
for name, fn, init in CLASSES:
    walls = {}
    for N in NS:
        ts = sorted(chain(fn, N, init) for _ in range(3))
        walls[N] = ts[1]
    xs = list(NS)
    ys = [walls[N] for N in NS]
    n = len(xs)
    sx = sum(xs)
    sy = sum(ys)
    sxx = sum(x * x for x in xs)
    sxy = sum(x * y for x, y in zip(xs, ys))
    slope = (n * sxy - sx * sy) / (n * sxx - sx * sx) * 1000.0  # us/call
    perop = {N: walls[N] / N * 1000.0 for N in NS}
    print(
        "P133-{}: the med3 walls {}; the slope fit = {:.2f} us/call (the residuals: {})".format(
            name,
            ", ".join("N=%d %.4f ms" % (N, walls[N]) for N in NS),  # noqa: UP031
            slope,
            " / ".join("N=%d %.2f us" % (N, perop[N]) for N in NS),  # noqa: UP031
        ),
        flush=True,
    )


# the kv-write class (the 256-block slice-assignment, the real prefill
# write unit)
def kvchain(N):
    for j in range(N):
        kv_buf[...] = kv_x
    t0 = time.perf_counter()
    mx.eval(kv_buf)
    return (time.perf_counter() - t0) * 1000.0


walls = {}
for N in NS:
    ts = sorted(kvchain(N) for _ in range(3))
    walls[N] = ts[1]
xs = list(NS)
ys = [walls[N] for N in NS]
n = len(xs)
sx = sum(xs)
sy = sum(ys)
sxx = sum(x * x for x in xs)
sxy = sum(x * y for x, y in zip(xs, ys))
slope = (n * sxy - sx * sy) / (n * sxx - sx * sx) * 1000.0
perop = {N: walls[N] / N * 1000.0 for N in NS}
print(
    "P133-kv_write_prefill_%dx%dx%d (the 256-block class): the med3 walls %s; the slope fit = %.2f us/write (the residuals: %s)"  # noqa: UP031
    % (
        256,
        NKV,
        D,
        ", ".join("N=%d %.4f ms" % (N, walls[N]) for N in NS),  # noqa: UP031
        slope,
        " / ".join("N=%d %.2f us" % (N, perop[N]) for N in NS),  # noqa: UP031
    ),
    flush=True,
)
print("P133-DONE", flush=True)
