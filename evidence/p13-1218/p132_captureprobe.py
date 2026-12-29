#!/usr/bin/env python3
"""P13.2 (cloudy P12 ruling, THE DECISIVE ONE): wire the dormant
decode_capture_* + DecodeArena path behind an env flag and measure the
decode step in-session, paired against base (one binary, the flag).

The env flag: mode = "base" (the capture code inert) or "capture"
(the protocol armed).

PROTOCOL (the W3 decode class, the prefill outside the timed region):
  - the arena is armed (64 MB); the KV cache + the prefill allocate
    from it, then the FLOOR is frozen (the per-step reset_to_floor
    keeps the cache addresses stable while the per-step allocations
    (the token-id + the intermediates) reuse the same addresses every
    step)
  - the first decode step = the RECORD step: reset_to_floor, the
    token-id (arena, the fixed record address), model() (build),
    capture_begin, mx.eval (the record compute + the capture record),
    capture_end_record(slot) (the exec launch re-computes the record
    token - the record step is 2x, stated, not the measured class)
  - the subsequent steps = the REPLAY steps: reset_to_floor, the
    token-id (arena, the same fixed address - the injection),
    capture_replay(slot) (the record exec re-launches; the per-token
    token-id is the only new input - the embedding reads it from the
    fixed address), read the record logits (the arena buffer, refilled
    by the replay)
  - the wall = the replay-step wall (the base: the model()+eval wall;
    the per-step argmax sync is after the timed region, stated)
  - the stream = the generated tokens (the bit-identical gate against
    base per rung)

PRE-REGISTERED READS (cloudy P12, written before any number exists):
  (a) capture works and removes >= 2 ms/token (>= 15% of the step)
      -> the campaign's biggest single item, the main line
  (b) capture works but removes < 1 ms -> the dispatch share is
      smaller than the residual implies, the fusion half carries
  (c) capture crashes or CHANGES OUTPUT -> a defect in our own unwired
      path, not a result: the gate is bit-identical streams against
      base (the determinism FAIL is already live with 3 faces, so a
      change must not add rows); bank the defect, the fusion half
      carries.
WHAT IS NOT ALLOWED: deciding this from the code comment about the old
rebuild-every-eval path being "a net loss" - that comment describes a
different mechanism; the build-once capture/replay has never been run.
The test answers, not the comment.
"""

import hashlib
import os
import sys
import time

os.chdir(os.path.expanduser("~/mlx-rocm"))
sys.path.insert(0, "harness")
import mlx.core as mx
import run as R

model_src = sys.argv[1]
prompt_path = sys.argv[2]
mode = sys.argv[3]  # "base" or "capture"
N_STEPS = int(sys.argv[4]) if len(sys.argv) > 4 else 256
CAP = mode == "capture"
mr = None
if CAP:
    from mlx.core import (
        rocm as mr,  # the binding is a submodule of mlx.core (init_rocm in mlx.cpp), not a top-level module
    )

model, tok, md = R.load_engine(model_src)
text = open(prompt_path).read()  # noqa: SIM115
ids = R.encode(tok, text, chat=True)
L = len(ids)
print("P132-PROMPT-TOKS %d mode=%s" % (L, mode), flush=True)  # noqa: UP031

from mlx_lm.generate import (  # mlx_lm 0.32.2: the cache factory is make_prompt_cache in mlx_lm.generate (the model classes do not expose make_cache)
    make_prompt_cache,
)

cache = make_prompt_cache(model, max_kv_size=None)

# the prefill (outside the timed region; the KV cache + the prefill
# intermediates in the NORMAL pool - the arena arms AFTER the prefill, the a4 fix)
logits = model(
    mx.array([ids]), cache=cache
)  # ids is a list (R.encode returns tokenizer.encode([text])[0]); [ids] = the batch dim
mx.eval(logits)
first_token = int(mx.argmax(logits[0, -1]))
if CAP:
    # the arena protocol (the a4 fix): the arena arms AFTER the prefill. Arming it
    # before the prefill (a3/a4) holds the prefill's cumulative working set (P >= 4 GB,
    # the bump pool never frees), the floor freezes at P, and the per-step window is
    # capacity - P: on the 16 GB card the arena must be >= P + D while coexisting with
    # ~12 GB of non-arena HBM - impossible (the a3 64 MB window-0 crash, the a4 4 GB
    # HBM-full crash). Armed after the prefill: the floor is 0, the per-step working
    # set D (the token-id + the intermediates, ~10-32 MB) fits the 512 MB arena, and
    # the KV stays in the normal pool (stable addresses across the steps). The record
    # step's allocations define D (printed after the record step).
    assert mr.decode_arena_begin(512 * 1024 * 1024), "the arena arm failed"
    mr.decode_arena_freeze_floor()  # floor = 0 (no arena allocation yet)
    print("P132-FLOOR-FROZEN high_water=%d" % mr.decode_arena_high_water(), flush=True)  # noqa: UP031
print("P132-PREFILL-DONE first_token=%d" % first_token, flush=True)  # noqa: UP031

record_logits = None
walls = []
stream = []
for i in range(N_STEPS):
    t0 = time.perf_counter()
    if CAP:
        mr.decode_arena_reset_to_floor()
        cur = stream[-1] if stream else first_token
        if i == 0:
            tid = mx.array([[cur]])  # the token-id (arena, the fixed record address)
            logits = model(tid, cache=cache)
            mr.decode_capture_begin()
            mx.eval(logits)
            ok = mr.decode_capture_end_record(0)
            if not ok:
                print("P132-CAPTURE-RECORD-FAIL", flush=True)
            record_logits = logits
            print(
                "P132-RECORD-STEP high_water=%d (the floor + D; D = this - the FLOOR-FROZEN value)"  # noqa: UP031
                % mr.decode_arena_high_water(),
                flush=True,
            )
        else:
            mx.array(
                [[cur]]
            )  # the token-id (arena, the same fixed address - the injection)
            ok = mr.decode_capture_replay(0)
            if not ok:
                print("P132-CAPTURE-REPLAY-FAIL", flush=True)
            logits = record_logits  # the arena buffer, refilled by the replay
    else:
        cur = stream[-1] if stream else first_token
        logits = model(mx.array([[cur]]), cache=cache)
        mx.eval(logits)
    t1 = time.perf_counter()
    walls.append(t1 - t0)
    stream.append(int(mx.argmax(logits[0, -1])))

# the wall (the replay steps for the capture arm - the record step is
# 2x, not the measured class; all steps for the base)
w = walls[1:] if CAP else walls
wmed = sorted(w)[len(w) // 2]
wmean = sum(w) / len(w)
print(
    "P132-DECODE-WALL %s: med=%.4f ms/step (%.2f tok/s), mean=%.4f ms/step, n=%d"  # noqa: UP031
    % (mode, wmed * 1000, 1000 / (wmed * 1000), wmean * 1000, len(w)),
    flush=True,
)
if CAP:
    print(
        "P132-ARENA high_water=%d overflowed=%s"  # noqa: UP031
        % (mr.decode_arena_high_water(), mr.decode_arena_overflowed()),
        flush=True,
    )
s = ",".join(map(str, stream))
print(f"P132-STREAM-SHA {hashlib.sha256(s.encode()).hexdigest()[:16]}", flush=True)
print("P132-STREAM-HEAD {}".format(" ".join(map(str, stream[:32]))), flush=True)
print("P132-DONE", flush=True)
