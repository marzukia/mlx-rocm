#!/usr/bin/env python3
"""P11.2 (cloudy P10 ruling): OUR SIDE, DE-INSTRUMENTED - the call count.
The W3 probe measures PHASES (attn/gemm/rest), not per-call, so the
"number of instrumented calls in that window" (N) is missing - this run
gets it. The count: wrap the mlx.core op-creation functions with a
counter (the model forward is Python - every op goes through an
mx.<op>() call), run ONE pure decode step (the W3 class: the
generate_step second yield, the prefill excluded), and report N.
The per-call floor = (probe total - the battery real step wall) / N,
then subtracted per phase to republish our split with both columns
(the reference-table class). No profiler, functional measurement,
med3 of 3 clean runs for the wall, the count from the med run."""

import os
import sys
import time
import types

os.chdir(os.path.expanduser("~/mlx-rocm"))
sys.path.insert(0, "harness")
import mlx.core as mx
import run as R
from mlx_lm.generate import generate_step

# --- the op-creation counter (wrap the array-returning mx functions) ---
_counter = [0]


def _wrap(fn):
    def wrapper(*a, **k):
        _counter[0] += 1
        return fn(*a, **k)

    wrapper.__name__ = getattr(fn, "__name__", "wrap")
    return wrapper


_wrapped = 0
for _name in dir(mx):
    if _name.startswith("_"):
        continue
    _obj = getattr(mx, _name)
    if (
        isinstance(_obj, types.BuiltinFunctionType)
        or callable(_obj)
        and not isinstance(_obj, type)
    ):
        try:
            # only the nanobind op functions (they take/return arrays);
            # skip the module-level non-op helpers by try/except on wrap
            setattr(mx, _name, _wrap(_obj))
            _wrapped += 1
        except Exception:  # noqa: BLE001, S110
            pass
print("P11-OPS-TRACKING wrapped=%d" % _wrapped, flush=True)  # noqa: UP031

model_src = "models/Phi-4-mini-instruct-q8full"
model, tok, md = R.load_engine(model_src)
text = open("harness/battery/identity_prompt.txt").read()  # noqa: SIM115
ids = R.encode(tok, text, chat=True)
L = len(ids)
print("PROMPT TOKS: %d" % L, flush=True)  # noqa: UP031


def med3(fn):
    ts = []
    for i in range(3):
        ts.append(fn())
    return sorted(ts)[1]


out = mx.array(ids, dtype=mx.int32)
# warm (fresh generator per iteration: the prefill + 2 decode steps)
for i in range(8):
    g = generate_step(out, model, max_tokens=2)
    next(g)
    t2, lp2 = next(g)
    mx.eval(lp2)


def decode_step():
    g = generate_step(out, model, max_tokens=2)
    next(g)  # the prefill + decode 1, outside the timed region
    _counter[0] = 0  # reset for the pure decode step
    t0 = time.perf_counter()
    _t2, lp2 = next(g)  # the pure decode step (the 980-context step)
    mx.eval(lp2)
    return time.perf_counter() - t0, _counter[0]


walls, counts = [], []
for i in range(3):
    w, c = decode_step()
    walls.append(w)
    counts.append(c)
    print("P11-STEP i=%d wall_ms=%.4f ops_seen=%d" % (i, w * 1000, c), flush=True)  # noqa: UP031
T_total = med3(lambda: decode_step()[0])
N = sorted(counts)[1]
print(
    "P11-DECODE-STEP total_ms=%.4f N_ops=%d (the med of 3; the per-call floor = (probe total - the battery real step wall 13.74 ms) / N)"  # noqa: UP031
    % (T_total * 1000, N),
    flush=True,
)
# the per-call floor against the W3 probe total (16.0942 ms) and the
# battery real step wall (13.74 ms, the w1bat scoreboard)
probe_total = 16.0942
real_wall = 13.74
overhead = probe_total - real_wall
floor = overhead / N * 1000.0  # ms -> the per-call floor in ms
print(
    "P11-FLOOR overhead_ms=%.4f N=%d per_call_floor=%.3f us/call (the W3 probe total 16.0942 vs the battery real step wall 13.74 = the 16%% offset; the floor is the same class as the reference's 18.2 us if ~9-20 us)"  # noqa: UP031
    % (overhead, N, floor * 1000),
    flush=True,
)
print("P11-DONE", flush=True)
