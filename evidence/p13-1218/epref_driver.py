#!/usr/bin/env python3
"""LEG RE-RANK (op 22:0xZ, via cloudy): the in-band prefill wall re-run on
the frozen 13.48 battery (the so 7d405d81, the wheel f961986, the p13
venv), the gate2 prefill wall class (the warmup 8 tokens unmeasured + the
3 measured replications of identity_run(gen=1)), one face per process,
serial (the ebar class). THE SCORED METRIC: the prefill wall (the prompt
process time) - the 80% min across prefill target (the op re-rank: the
decode work is parked, the prefill is the scored criterion). THE 4
PREFERRED faces (llama32, mistral, nemotron, phi4-mini) + llama31 (the
2416/2516 stability check, 3 clean replications, the known pin row, the
determinism item stays open). Report: per-face median/3 + min/3 (the
prefill wall ms + the prefill_tok_s). NO SPEED SENTENCE (the standing
instrument rule).
usage: epref_driver.py <model_id> <model_src>
"""

import os
import statistics
import sys
import time

sys.path.insert(0, os.path.expanduser("~/mlx-rocm/harness"))
os.chdir(os.path.expanduser("~/mlx-rocm"))
import run as R

model_id, model_src = sys.argv[1], sys.argv[2]
t0 = time.time()
model, tok, md = R.load_engine(model_src)
load_s = time.time() - t0
text = (R.BATTERY / "identity_prompt.txt").read_text()
prefill_ids = R.encode(tok, text, chat=True)
print(
    "B-EPREF-START %s load=%.1f s prefill_tokens=%d (the frozen 13.48 battery, the gate2 prefill wall class)"  # noqa: UP031
    % (model_id, load_s, len(prefill_ids)),
    flush=True,
)
R.identity_run(model, tok, prefill_ids, 8)  # the warmup, unmeasured (the gate2 class)
pre_walls = []
for i in range(3):
    t0 = time.perf_counter()
    R.identity_run(model, tok, prefill_ids, 1)
    pre_walls.append(time.perf_counter() - t0)
med = statistics.median(pre_walls)
mn = min(pre_walls)
print(
    "B-EPREF-RESULT {} prefill_walls_ms={} median={:.1f} min={:.1f} prefill_tok_s={:.2f} (the 3 replications, the gate2 class, the warmup 8 unmeasured)".format(
        model_id,
        ["%.1f" % (w * 1000) for w in pre_walls],
        med * 1000,
        mn * 1000,
        len(prefill_ids) / med,
    ),
    flush=True,
)
print("B-EPREF-DONE", flush=True)
