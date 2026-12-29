#!/usr/bin/env python3
# P13.1 (cloudy P12 ruling): the per-op cost AT THE REAL SHAPES.
# The P12.1 4 KB microbenchmark measured the MINIMUM (the 1024-float
# tensor); the real small ops run on the model's shapes (the config:
# hidden 3072, heads 24 / kv 8 / head_dim 128, intermediate 8192 - the
# model's config.json, the stated deviation from the ruling's "2560").
# The per-token small-op classes: the norm 1x3072, the rope q/k pairs
# (the [1,24,1,128] / [1,8,1,128] calls), the residual adds 1x3072, the
# silu+mul at the intermediate width 1x8192, the transposes as they are
# actually called (the [1,1,24,128] <-> [1,24,1,128] class - the reshape
# is a view, the transpose is the kernel).
# Same protocol as the 4 KB arm: the dependency chain, med3, 3 point
# counts (N = 50/200/800), the wall = the eval of the pre-built chain,
# the slope fit + the residuals printed (the per-op at each N).
# Deliverable: the per-class launch+execution cost, so the two halves of
# the rest bucket get measured rather than subtracted.
import os
import time

os.chdir(os.path.expanduser("~/mlx-rocm"))
import mlx.core as mx
from mlx.nn import RMSNorm, silu

H, I = 3072, 8192
norm = RMSNorm(H, eps=1e-5)


def chain(fn, N, init):
    y = init
    for j in range(N):
        y = fn(y)
    t0 = time.perf_counter()
    mx.eval(y)
    return (time.perf_counter() - t0) * 1000.0  # ms


CLASSES = (
    ("norm_1x3072", lambda y: norm(y), mx.ones((1, H))),
    (
        "rope_q_24x128",
        lambda y: mx.fast.rope(
            y, 128, traditional=False, base=10000.0, scale=1.0, offset=0
        ),
        mx.ones((1, 24, 1, 128)),
    ),
    (
        "rope_k_8x128",
        lambda y: mx.fast.rope(
            y, 128, traditional=False, base=10000.0, scale=1.0, offset=0
        ),
        mx.ones((1, 8, 1, 128)),
    ),
    ("add_1x3072", lambda y: y + 1.0, mx.ones((1, H))),
    ("silu_mul_1x8192", lambda y: silu(y) * y, mx.ones((1, I))),
    ("transpose_24x128", lambda y: y.transpose(0, 2, 1, 3), mx.ones((1, 1, 24, 128))),
)

# the warm (the kernel cache for each class)
for name, fn, init in CLASSES:
    y = init
    for j in range(800):
        y = fn(y)
    mx.eval(y)

NS = (50, 200, 800)
for name, fn, init in CLASSES:
    walls = {}
    for N in NS:
        ts = sorted(chain(fn, N, init) for _ in range(3))
        walls[N] = ts[1]
    # the slope fit + the residuals (the per-op at each N)
    xs = list(NS)
    ys = [walls[N] for N in NS]
    n = len(xs)
    sx = sum(xs)
    sy = sum(ys)
    sxx = sum(x * x for x in xs)
    sxy = sum(x * y for x, y in zip(xs, ys))
    slope_ms = (n * sxy - sx * sy) / (n * sxx - sx * sx)  # ms/op
    intercept_ms = (sy - slope_ms * sx) / n  # ms
    perop = {N: walls[N] / N * 1000.0 for N in NS}  # us/op at each N
    print(
        "P131-{}: the med3 walls {}; the slope fit = {:.2f} us/op (the intercept {:.1f} ms); the residuals (the per-op at each N): {}".format(
            name,
            ", ".join("N=%d %.4f ms" % (N, walls[N]) for N in NS),  # noqa: UP031
            slope_ms * 1000.0,
            intercept_ms,
            " / ".join("N=%d %.2f us" % (N, perop[N]) for N in NS),  # noqa: UP031
        ),
        flush=True,
    )
print("P131-DONE", flush=True)
