#!/usr/bin/env python3
"""P13.2 session add (cloudy P13.1 ruling item 4): the kv-cache write
class, measured at the real cache shape (the MISSING CLASS - 64
launches/token = 14% of the rest count, no measured cost before this).

The real call (cache.py:347-352, the steady-state path): the
slice-assignment self.keys[..., prev:offset, :] = keys - a strided copy
of [1, n_kv_heads, 1, head_dim] into the pre-allocated
[1, n_kv_heads, 256, head_dim] cache buffer (the phi4 shapes:
n_kv_heads 8, head_dim 128, the 256-step block; the bf16 class).

Same protocol as the P13.1 arm (the chain, med3, 3 point counts, the
residuals printed): N slice-writes into the pre-allocated buffer
(cycling the 256 slots), the wall = the eval of the chain.
"""

import os
import time

os.chdir(os.path.expanduser("~/mlx-rocm"))
import mlx.core as mx

NKV, D, BLOCK = 8, 128, 256
buf = mx.zeros((1, NKV, BLOCK, D), dtype=mx.bfloat16)
x = mx.ones(
    (1, NKV, D), dtype=mx.bfloat16
)  # 3D single-slot write (the slice buf[:, :, j % BLOCK, :] is 3D [1, NKV, D] in this build; the 4D source fails the broadcast)


def chain(N):
    for j in range(N):
        buf[:, :, j % BLOCK, :] = x
    t0 = time.perf_counter()
    mx.eval(buf)
    return (time.perf_counter() - t0) * 1000.0  # ms


# the warm (the copy kernel cache)
for j in range(800):
    buf[:, :, j % BLOCK, :] = x
mx.eval(buf)

NS = (50, 200, 800)
walls = {}
for N in NS:
    ts = sorted(chain(N) for _ in range(3))
    walls[N] = ts[1]
xs = list(NS)
ys = [walls[N] for N in NS]
n = len(xs)
sx = sum(xs)
sy = sum(ys)
sxx = sum(x * x for x in xs)
sxy = sum(x * y for x, y in zip(xs, ys))
slope = (n * sxy - sx * sy) / (n * sxx - sx * sx) * 1000.0  # us/write
perop = {N: walls[N] / N * 1000.0 for N in NS}
print(
    "P132KV-kv_write_%dx%dx%dx%d: the med3 walls %s; the slope fit = %.2f us/write (the residuals: %s)"  # noqa: UP031
    % (
        1,
        NKV,
        BLOCK,
        D,
        ", ".join("N=%d %.4f ms" % (N, walls[N]) for N in NS),  # noqa: UP031
        slope,
        " / ".join("N=%d %.2f us" % (N, perop[N]) for N in NS),  # noqa: UP031
    ),
    flush=True,
)
print("P132KV-DONE", flush=True)
