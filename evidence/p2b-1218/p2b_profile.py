#!/usr/bin/env python3
"""P2B (the branch-(b) hunt, 12-18): the reconstruction with the BATTERY'S
EXACT pre-gate2 sequence. P2 (the unmodified battery) printed 173.1 ms
(the ~174 class); the reconstruction (P1B/P1C) printed 148.8/149.4 ms. The
branch-(b) hunt: what does the real run do that the reconstruction does not?
The named candidate: the battery driver's pre-gate2 sequence (the
battery_driver.py main()) = the 2x512 streams identity runs + the gate1
(the 2x512 identity runs with the pin comparison) + the 8x warmup
(identity_run(..., 8), the 8-decode warmups) - vs the reconstruction's
2x512 + the 8x1-decode warmups. This run reproduces the battery's exact
sequence (the streams + the gate1 + the 8x8-decode warmup) and measures the
gate2 region (identity_run(..., 1), the med3).
The pre-registered read: if the region now prints ~173 (within ~5 ms of the
P2's 173.1), the cause is the battery protocol's warmup (the gate1's 2x512 +
the 8x8-decode warmup vs the reconstruction's 2x512 + the 8x1-decode) - a
named mechanism, not 'state'; if it stays at ~149, the delta is elsewhere
(the next candidates: the gate1's pin comparison, the driver's overhead)."""

import os
import sys
import time

os.chdir("$HOME/mlx-rocm")
sys.path.insert(0, "harness")
import run as R

model_src = "models/Phi-4-mini-instruct-q8full"
model, tok, md = R.load_engine(model_src)
text = open("harness/battery/identity_prompt.txt").read()  # noqa: SIM115
ids = R.encode(tok, text, chat=True)
L = len(ids)
print("P2B PROMPT TOKS: %d" % L, flush=True)  # noqa: UP031


def region_wall():
    t0 = time.perf_counter()
    R.identity_run(model, tok, ids, 1)
    return time.perf_counter() - t0


# the battery's EXACT pre-gate2 sequence (the battery_driver.py main()):
# the 2x512 streams identity runs + the gate1 (the 2x512 identity runs with
# the pin comparison) + the 8x warmup (identity_run(..., 8), the 8-decode)
id128_prompt, _seg = R.chat_closed_ids(tok, text, 128)
R.identity_run(model, tok, id128_prompt, 512)  # the streams' id128
R.identity_run(model, tok, ids, 512)  # the streams' idfull
g1 = R.gate1(
    model,
    tok,
    "phi4-mini",
    512,
    set_pin=False,
    chat=True,
    lengths={"id128": 128, "idfull": None},
)
print("P2B-GATE1 %s" % {k: g1[k] for k in g1 if k in ("id128", "idfull")}, flush=True)
for i in range(8):
    R.identity_run(model, tok, ids, 8)  # the gate2's 8-decode warmups


def med3(fn):
    ts = [fn() for _ in range(3)]
    return sorted(ts)[1]


W = med3(region_wall)
print(
    "P2B-REGION (the battery's exact pre-gate2 sequence, the gate2 region med3) W=%.4f ms (the P2 battery's own number: 173.1; the reconstruction: 148.8/149.4)"
    % (W * 1000),
    flush=True,
)
print("P2B-DONE", flush=True)
