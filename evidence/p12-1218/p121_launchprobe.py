#!/usr/bin/env python3
# P12.1 (cloudy P11+P11b ruling): the per-launch cost, measured directly.
# our own wheel (the installed battery wheel, the W3 probe class): a
# chain of N tiny elementwise ops (y = y + 1.0, N times - the
# dependency chain = the real per-token cost class), N = 100/400/1600,
# the same tensor, med3 each, wall time vs N. The slope = our
# microseconds-per-launch, measured rather than inferred (kills the
# "13 us each" arithmetic in favour of a measurement).
import os
import time

os.chdir(os.path.expanduser("~/mlx-rocm"))
import mlx.core as mx

# the warm (the allocator + the kernel cache, the W3 probe discipline)
x = mx.array([1.0] * 1024)
for i in range(5):
    y = x
    for j in range(1600):
        y = y + 1.0
    mx.eval(y)


def chain(N):
    y = x
    for j in range(N):
        y = y + 1.0
    t0 = time.perf_counter()
    mx.eval(y)
    return (time.perf_counter() - t0) * 1000.0  # ms


walls = {}
for N in (100, 400, 1600):
    ts = sorted(chain(N) for _ in range(3))
    walls[N] = ts[1]
    print(
        "P121-N=%d med3_wall_ms=%.4f (the 3 runs: %s)"  # noqa: UP031
        % (N, ts[1], ", ".join(f"{t:.4f}" for t in ts)),
        flush=True,
    )

# the slope: the endpoint (w1600 - w100)/1500 + the 3-point fit
slope_ep = (walls[1600] - walls[100]) / 1500.0 * 1000.0  # us/op
xs = [100, 400, 1600]
ys = [walls[100], walls[400], walls[1600]]
n = 3
sx = sum(xs)
sy = sum(ys)
sxx = sum(x * x for x in xs)
sxy = sum(x * y for x, y in zip(xs, ys))
slope_fit = (n * sxy - sx * sy) / (n * sxx - sx * sx) * 1000.0  # us/op
print(
    f"P121-SLOPE endpoint=(w1600-w100)/1500 = {slope_ep:.2f} us/op; the 3-point fit = {slope_fit:.2f} us/op (the med3 walls: 100={walls[100]:.4f} ms, 400={walls[400]:.4f} ms, 1600={walls[1600]:.4f} ms)",
    flush=True,
)
# the per-candidate projection (the P12.3 design input, the decode
# launch counts from the P11.3 enumeration): the count x the slope
for name, cnt in (
    ("transpose", 128),
    ("rope", 64),
    ("kv_write", 64),
    ("swiglu", 64),
    ("add", 64),
    ("norm", 64),
):
    print(
        "P121-CANDIDATE %s: %d launches/token x %.2f us = %.3f ms/token (the >= 2 ms/token bar)"  # noqa: UP031
        % (name, cnt, slope_fit, cnt * slope_fit / 1000.0),
        flush=True,
    )
print("P121-DONE", flush=True)
