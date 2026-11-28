#!/usr/bin/env python3
# S5-2 RUN 6 task 1 — the LOCAL pure-copy bandwidth floor (this box / this userland).
#
# The 631.8 GB/s figure on the lane record is the neon-LANE floor from a DIFFERENT
# box-userland; it must not appear as a % basis anywhere in this leg. This script
# measures the floor on THIS box / THIS userland, per the t2199 M=1-class method:
# D2D (read + write) plus H2D / D2H (one-way across the link) where the class applies.
#
# Conventions (recorded, defensible):
#   D2D copy BW  = 2*N / time  (a copy reads N and writes N = 2N bytes of memory traffic)
#   READ BW      = N / time    (a sum over the buffer reads N, writes a small accumulator)
#   H2D BW       = N / time    (N bytes across the PCIe link, host -> device)
#   D2H BW       = N / time    (N bytes across the PCIe link, device -> host)
# N = 512 MB (saturates both HBM and the PCIe link; well under the 14.53 GB cap).
import time
import mlx.core as mx
import numpy as np

MB = 1024 * 1024
N = 512 * MB
ITERS = 15
WARM = 3


def tavg(fn, n=ITERS, w=WARM):
    for _ in range(w):
        fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n


# --- D2D copy (read N + write N = 2N; `a * 2.0` is the same memory traffic as a
# pure copy -- read N, write N -- with a trivial per-element compute) ---
a = mx.zeros(N // 4, dtype=mx.float32)
mx.eval(a)


def d2d():
    c = a * 2.0
    mx.eval(c)


t = tavg(d2d)
d2d_bw = 2 * N / t / 1e9

# --- pure read (sum over N; the write is a small accumulator) ---
def read():
    s = mx.sum(a)
    mx.eval(s)


t = tavg(read)
read_bw = N / t / 1e9

# --- H2D (host -> device, N across the link) ---
host = np.random.rand(N // 4).astype(np.float32)


def h2d():
    dev = mx.array(host)
    mx.eval(dev)


t = tavg(h2d)
h2d_bw = N / t / 1e9

# --- D2H (device -> host, N across the link) ---
dev2 = mx.zeros(N // 4, dtype=mx.float32)
mx.eval(dev2)


def d2h():
    h = np.array(dev2)


t = tavg(d2h)
d2h_bw = N / t / 1e9

print("BWFLOOR device=0 N=%.0fMB iters=%d" % (N / 1e6, ITERS))
print("D2D_copy_GB/s=%.2f  READ_GB/s=%.2f  H2D_GB/s=%.2f  D2H_GB/s=%.2f"
      % (d2d_bw, read_bw, h2d_bw, d2h_bw))
