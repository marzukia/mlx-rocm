#!/usr/bin/env python3
"""P1-CONF (cloudy R2(a) confirmation, 12-18): the 30 ms state-offset question.
One process, two phases (the profile warmup vs the battery-exact warmup
sequence), the clock_sample (run.py:429) recorded in each phase to name the
state. The GATE2 measurement = identity_run(model, tokenizer, prefill_ids, 1)
(the battery's exact timed region, run.py:463-468). The question: does the
battery-exact warmup (the gate1 2x512-token decode generations + the 8
warmups) move the wall from the profiled 143.8 toward the banked battery
173.8 (the warmup-sequence state) or stay at 143.8 (the clock/thermal state,
named from the samples)?"""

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
print("P1CONF PROMPT TOKS: %d" % L, flush=True)  # noqa: UP031


def prefill_wall():
    g = generate_step(mx.array(ids, dtype=mx.int32), model, max_tokens=2)
    t0 = time.perf_counter()
    _t2, lp2 = next(g)
    mx.eval(lp2)
    return time.perf_counter() - t0


def med3(fn):
    ts = [fn() for _ in range(3)]
    return sorted(ts)[1]


# PHASE A: the profile warmup (8 x prefill + 2 decode)
for i in range(8):
    g = generate_step(mx.array(ids, dtype=mx.int32), model, max_tokens=2)
    next(g)
    t2, lp2 = next(g)
    mx.eval(lp2)
print(f"P1CONF-CLOCK-A {R.clock_sample(1.0)}", flush=True)
W_A = med3(prefill_wall)
print("P1CONF-PHASE-A (profile warmup) W=%.4f ms" % (W_A * 1000), flush=True)

# PHASE B: the battery-exact warmup sequence (the gate1 2x512 identity runs +
# the 8 warmup identity_runs) + the GATE2 measurement (identity_run(..., 1))
id128_prompt, _seg = R.chat_closed_ids(tok, text, 128)
R.identity_run(model, tok, id128_prompt, 512)
R.identity_run(model, tok, ids, 512)
R.identity_run(model, tok, ids, 8)
print(f"P1CONF-CLOCK-B {R.clock_sample(1.0)}", flush=True)


def gate2_wall():
    t0 = time.perf_counter()
    R.identity_run(model, tok, ids, 1)
    return time.perf_counter() - t0


W_B = med3(gate2_wall)
print("P1CONF-PHASE-B (battery-exact warmup) W=%.4f ms" % (W_B * 1000), flush=True)

print(
    f"P1CONF-DELTA A={W_A * 1000:.4f} B={W_B * 1000:.4f} delta={(W_B - W_A) * 1000:.4f} ms (the banked battery 173.8)",
    flush=True,
)
print("P1CONF-DONE", flush=True)
