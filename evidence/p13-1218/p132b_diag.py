#!/usr/bin/env python3
"""P13.2b (the a5 hang bisection, the A/B/C/D matrix, cloudy control C15):
one tool, four arms, each in its own result file (one dir per attempt, the
session START line inside). The matrix answers WHICH arm spins - the arena
or the capture - without guessing:
  arm A "arena"   : the arena armed AFTER the prefill (the a5 shape minus
                   the capture), the floor = 0, the per-step reset_to_floor,
                   the normal eval (no capture)
  arm B "capture" : the capture only (no arena): the record step (the build,
                   the capture_begin, the eval under capture, the end_record)
                   + the replay steps (the token-id injection, the replay)
  arm C "both"    : the a5 shape (the arena after the prefill + the capture)
  arm D "base"    : neither (the base control: the normal decode)
The B-lines mark the sub-steps (the hang point = the last B-line printed
before the timeout). The a5 evidence: the phi4_cap arm hung after
P132-PREFILL-DONE (no P132-RECORD-STEP, the GPU idle 3%, the 56-thread
process at 99% CPU, 5+ min no log progress); the corrected bisection
printed B6-CAPTURE-BEGIN ok=True then nothing (the eval under capture,
the B7 line, never printed).
"""

import hashlib
import os
import sys
import time
from datetime import UTC, datetime

os.chdir(os.path.expanduser("~/mlx-rocm"))
sys.path.insert(0, "harness")
import mlx.core as mx
import run as R
from mlx.core import rocm as mr
from mlx_lm.generate import make_prompt_cache

model_src = sys.argv[1]
prompt_path = sys.argv[2]
ARM = sys.argv[3]  # arena | capture | both | base
N_STEPS = int(sys.argv[4]) if len(sys.argv) > 4 else 10
# The arena window (the cloudy 17:43Z accepted spec: the post-prefill arming,
# the 512 MB window, configurable to 2 GB): the env override, the 2 GB cap
# asserted (the sizing verdict: the headroom above the 85% cap is 2.56 GB;
# a window > 2 GB is outside the measured-safe range).
ARENA_BYTES = int(os.environ.get("MLX_ROCM_DECODE_ARENA_BYTES", 512 * 1024 * 1024))  # noqa: PLW1508
assert ARENA_BYTES <= 2 * 1024 * 1024 * 1024, (
    "the arena window is configurable to 2 GB (the sizing verdict)"
)
USE_ARENA = ARM in ("arena", "both")
USE_CAPTURE = ARM in ("capture", "both")


def B(tag, msg):
    # the instrument fix (cloudy 17:18Z, standing from tonight): every
    # instrument line carries HH:MM:SS.mmm (at the line end, the ^B- grep
    # stays); the flush is per print.
    now = datetime.now(UTC)
    print(
        "B-%s %s ts=%s.%03d"  # noqa: UP031
        % (tag, msg, now.strftime("%H:%M:%S"), now.microsecond // 1000),
        flush=True,
    )


B(
    "0-START",
    "arm={} wheel_so_md5={} {}".format(
        ARM, "see the nohup stamp", time.strftime("%H:%M:%S", time.gmtime())
    ),
)

model, tok, md = R.load_engine(model_src)
text = open(prompt_path).read()  # noqa: SIM115
ids = R.encode(tok, text, chat=True)
B("2-LOAD-DONE", "prompt_toks=%d" % len(ids))  # noqa: UP031

cache = make_prompt_cache(model, max_kv_size=None)


def kv_state(tag):
    # The per-step cache state dump (the r5a6 stream-mismatch localizer): the
    # keys buffer shape + the offset + the start_position + the keys hash
    # (the tolist sync is fine - the base arm is already synced; the both arm
    # syncs after the replay launch, before the argmax read).
    c0 = cache[0]
    if hasattr(c0, "keys") and c0.keys is not None:
        mx.eval(c0.keys)
        ksha = hashlib.sha256(
            bytes(c0.keys.flatten().astype(mx.uint8).tolist())
        ).hexdigest()[:12]
        B(
            tag,
            "kshape=%s offset=%d start=%d ksha=%s"  # noqa: UP031
            % (
                tuple(c0.keys.shape),
                c0.offset,
                getattr(c0, "start_position", -1),
                ksha,
            ),
        )
    else:
        B(tag, "keys=None")


kv_state("KV-PRE")
logits = model(mx.array([ids]), cache=cache)
mx.eval(logits)
first_token = int(mx.argmax(logits[0, -1]))
B("3-PREFILL-DONE", "first_token=%d" % first_token)  # noqa: UP031
kv_state("KV-POST-PREFILL")

if USE_ARENA:
    assert mr.decode_arena_begin(ARENA_BYTES), "the arena arm failed"
    mr.decode_arena_freeze_floor()
    B(
        "1-ARENA",
        "floor=0 high_water=%d window=%d" % (mr.decode_arena_high_water(), ARENA_BYTES),  # noqa: UP031
    )

record_logits = None
walls = []
stream = []
for i in range(N_STEPS):
    t0 = time.perf_counter()
    cur = stream[-1] if stream else first_token
    if USE_ARENA:
        mr.decode_arena_reset_to_floor()
    if i == 0 and USE_CAPTURE:
        tid = mx.array([[cur]])
        B(
            "4-TID-ALLOC",
            "high_water=%d" % mr.decode_arena_high_water() if USE_ARENA else "no-arena",  # noqa: UP031
        )
        logits = model(tid, cache=cache)
        B("5-BUILD-DONE", "")
        ok = mr.decode_capture_begin()
        B("6-CAPTURE-BEGIN", f"ok={ok}")
        if not ok:
            B("6b-BEGIN-FAIL", "the capture begin failed")
            sys.exit(2)
        mx.eval(logits)
        B("7-EVAL-DONE", "the record eval under capture")
        ok = mr.decode_capture_end_record(0)
        B(
            "8-END-RECORD",
            (
                "ok=%s high_water=%d" % (ok, mr.decode_arena_high_water())  # noqa: UP031
                if USE_ARENA
                else f"ok={ok}"
            ),
        )
        if not ok:
            B("8b-END-RECORD-FAIL", "")
            sys.exit(3)
        record_logits = logits
    elif i > 0 and USE_CAPTURE:
        mx.array(
            [[cur]]
        )  # the token-id injection (the arena at offset 0, or the normal pool)
        ok = mr.decode_capture_replay(0)
        B("9-REPLAY", "step=%d ok=%s" % (i, ok))  # noqa: UP031
        if not ok:
            sys.exit(4)
        logits = record_logits
    else:
        logits = model(mx.array([[cur]]), cache=cache)
        mx.eval(logits)
    t1 = time.perf_counter()
    walls.append(t1 - t0)
    tok = int(mx.argmax(logits[0, -1]))
    stream.append(tok)
    kv_state("KV")
    if USE_ARENA:
        B(
            "HW",
            "step=%d high_water=%d overflowed=%s (the per-step working set above the floor 0; the window = %d bytes; overflow = the normal pool)"  # noqa: UP031
            % (
                i + 1,
                mr.decode_arena_high_water(),
                mr.decode_arena_overflowed(),
                ARENA_BYTES,
            ),
        )

wmed = sorted(walls)[len(walls) // 2]
B("10-WALL", "arm=%s med=%.4f ms/step n=%d" % (ARM, wmed * 1000, len(walls)))  # noqa: UP031
B("11-STREAM-SHA", hashlib.sha256(",".join(map(str, stream)).encode()).hexdigest()[:16])
B("11b-STREAM-HEAD", " ".join(map(str, stream[:16])))
B("12-DONE", "")
