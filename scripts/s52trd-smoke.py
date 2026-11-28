#!/usr/bin/env python3
# S5-2 RUN 3: the 2-call trace smoke (the S4(1) infra gotcha binds).
# Two bf16 matmuls with time.monotonic() windows; the session script
# then verifies the SDK-injected kernel trace landed rows with
# End>Start and start timestamps inside the windows (the CLOCK_
# MONOTONIC domain check) before any real leg fires.
import time

import mlx.core as mx

a = mx.ones((1024, 1024), dtype=mx.bfloat16)
b = mx.ones((1024, 1024), dtype=mx.bfloat16)
t0 = time.monotonic()
y = a @ b
mx.eval(y)
t1 = time.monotonic()
print("SMOKE-CALL0 t0=%.9f t1=%.9f" % (t0, t1), flush=True)
t0 = time.monotonic()
y = a @ b
mx.eval(y)
t1 = time.monotonic()
print("SMOKE-CALL1 t0=%.9f t1=%.9f" % (t0, t1), flush=True)
del y, a, b
print("SMOKE-DONE", flush=True)
