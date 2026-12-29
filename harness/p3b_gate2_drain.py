#!/usr/bin/env python3
"""P3b (cloudy t4105 ordered experiment, 12-18): the real driver, call
order identical, plus ONE explicit full drain (evaluate/sync the pending
stream work) immediately BEFORE each region measure, and print the
drain's own wall per measure. That drain wall IS the contamination
amount, measured directly instead of inferred.
The P3 result (branch (b) of its pre-registered read): the in-driver
region with instrumentation on lands 149.50 ms (the P2 uninstrumented
driver 173.1). The units correction (the P2 json, the banked artifact):
the full_walls [7.2162, 7.2045, 7.2105] are SECONDS - the completed
512-token generation (the prefill 0.173 s + the 511 decode steps 7.037 s;
the cross-checks: decode_tok_s 72.61 = 511/7.0374, the ms_per_step
13.772 x 512 = 7.05 s, the P3 full walls the same 7.2 s class) - the
'7.2 ms enqueue' read does not hold at the units, so the pending-backlog
mechanism is tested directly here.
PRE-REGISTERED READ (cloudy, written now, no third branch):
(a) the region drops to ~151-156 and the drain wall lands ~11-22 ms ->
the prefill number is contaminated by prior decode work: the harness is
the defect, the board's prefill column is re-measured on the fixed
protocol for ALL SEVEN faces before ANY milestone verdict for ANY face,
and both the old and new numbers go to the operator (the fix must not
silently flatter us);
(b) the region stays ~173 with the drain explicit -> the backlog is not
the cause, the 22 ms is inside the region itself, and P3's piece table
carries the target.
Same discipline as always: one result file per measure (the per-run json,
the H1 unique file), the launcher committed before the first run, the
wheel + lib digest in the log (the driver's own wheel_stamp), nohup, and
machine time from the launcher's own START/DONE lines."""

import json
import os
import sys
import time

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(root, "harness"))
os.chdir(root)
import battery_driver as BD
import mlx.core as mx
import run as R
from mlx_lm.generate import generation_stream

model_id, model_src = "phi4-mini", "models/Phi-4-mini-instruct-q8full"
out_dir = "/tmp/p3b"
run_tag = "p3b-phi4-mini-1"
os.makedirs(out_dir, exist_ok=True)

t0 = time.time()
model, tok, md = R.load_engine(model_src)
load_s = time.time() - t0
text = (R.BATTERY / "identity_prompt.txt").read_text()
full_ids = R.encode(tok, text, chat=True)
id128_prompt, _seg = R.chat_closed_ids(tok, text, 128)
print("P3B PROMPT TOKS: %d" % len(full_ids), flush=True)  # noqa: UP031


def full_drain():
    # ONE explicit full drain: evaluate/sync the pending stream work on
    # the battery's generation stream (the thread-local stream,
    # generate.py:234 - the same stream the model calls run in). The
    # dummy array is enqueued AFTER all prior stream work, so its eval
    # completes only when the backlog is drained; the wall = the
    # contamination amount, measured directly.
    t0 = time.perf_counter()
    with mx.stream(generation_stream):
        x = mx.array([1.0])
        mx.eval(x)
    return time.perf_counter() - t0


def region_wall():
    # the driver's exact timed region (run.py:463-468)
    t0 = time.perf_counter()
    R.identity_run(model, tok, full_ids, 1)
    return time.perf_counter() - t0


# the driver's EXACT sequence (battery_driver.py main): the streams + the
# gate1 (set_pin=False, as the driver)
R.identity_run(model, tok, id128_prompt, 512)
R.identity_run(model, tok, full_ids, 512)
R.gate1(
    model,
    tok,
    model_id,
    512,
    set_pin=False,
    chat=True,
    lengths={"id128": 128, "idfull": None},
)

# the driver's EXACT gate2 loop (run.py:461-490): the 1x8 warmup + the
# 3x [region(1), full(512)] alternation, with ONE explicit full drain
# immediately before each region measure (the ordered P3b experiment)
measures = []
R.identity_run(model, tok, full_ids, 8)  # the gate2's warmup, unmeasured
for i in range(3):
    d = full_drain()
    r = region_wall()
    f0 = time.perf_counter()
    R.identity_run(model, tok, full_ids, 512)
    fw = time.perf_counter() - f0
    measures.append(
        {
            "i": i,
            "drain_ms": round(d * 1000, 4),
            "region_ms": round(r * 1000, 4),
            "full_wall_s": round(fw, 4),
        }
    )
    print(
        "P3B-MEASURE-%d drain=%.4f region=%.4f | full_wall=%.4f"  # noqa: UP031
        % (i, d * 1000, r * 1000, fw),
        flush=True,
    )

W_region = sorted(m["region_ms"] for m in measures)[1]
W_drain = sorted(m["drain_ms"] for m in measures)[1]
print(
    f"P3B-REGION (the driver's own region, the drain explicit, med3) W={W_region:.4f} ms (the uninstrumented driver P2: 173.1; P3 in-driver with instrumentation: 149.50)",
    flush=True,
)
print(
    "P3B-DRAIN med3={:.4f} ms (the per-measure: {}) (the pre-registered read: (a) the region ~151-156 + the drain ~11-22 ms = the contamination; (b) the region ~173 + the drain explicit = the backlog is not the cause, the 22 ms is inside the region itself, P3's piece table carries the target)".format(
        W_drain, [m["drain_ms"] for m in measures]
    ),
    flush=True,
)
print("P3B-FULL-WALLS %s" % [m["full_wall_s"] for m in measures], flush=True)

# the per-run json (the H1 fix: the unique file, no clobber) + the binary
# stamp (the driver's own wheel_stamp: the wheel + the libmlx md5 + the
# repo commit/dirty state)
stamp = BD.wheel_stamp(root)
json.dump(
    {
        "model_id": model_id,
        "load_s": round(load_s, 1),
        "stamp": stamp,
        "measures": measures,
        "region_med3_ms": W_region,
        "drain_med3_ms": W_drain,
        "pre_walls_ms": [m["region_ms"] for m in measures],
        "drain_walls_ms": [m["drain_ms"] for m in measures],
        "full_walls_s": [m["full_wall_s"] for m in measures],
    },
    open(os.path.join(out_dir, run_tag + ".json"), "w"),  # noqa: SIM115
    indent=1,
)
print("P3B-DONE", flush=True)
