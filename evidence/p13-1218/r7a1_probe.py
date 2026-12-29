#!/usr/bin/env python3
"""P13.2b round 7 (a) (the cloudy 19:18Z ruling: the 0.29 is not yet a number -
three holes, one session closes them): (i) THE VACUITY TEST (mandatory):
print the captured graph's node count (the [cap] captured N nodes line, the
end_record dbg print, the MLX_PURE_DEBUG=1) and compare it with the real
step's 973. If the captured graph is a fraction of the model (a
short-circuited record eval), the 0.29 measures a stub, not a step - the
replay "worked" (9/9 ok) proves execution, not completeness. (ii) THE
SAME-CONTENT CONTROL: the replay and the real-step arms back to back on the
same wheel, same frozen content, so the walls compare in-session (the 12.5
ms difference may not cross sessions - the 8-10% same-face drift is banked).
(iii) THE SHAPE DISCLOSURE: print the replayed KV length per replayed step
(frozen) next to the real step's (growing), so the read states what share of
the 12.5 ms is work-shape inflation rather than dispatch.

ONE session, two arms, ~30 s, ONE wheel (the so md5 per arm). The real-step
arm (the base, 30 steps, the r6a class) + the replay arm (the both: the
arena + the capture + the (d)+(e) fixes, 30 steps, the r5a8 class). The
MLX_PURE_DEBUG=1 for the replay arm (the [cap] node count print).
"""

import hashlib
import os
import re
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
N_STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 30
DOTFILE = "/tmp/r7a1_graph_%d.dot" % os.getpid()  # noqa: UP031


def B(tag, msg):
    now = datetime.now(UTC)
    print(
        "B-%s %s ts=%s.%03d"  # noqa: UP031
        % (tag, msg, now.strftime("%H:%M:%S"), now.microsecond // 1000),
        flush=True,
    )


def op_count(logits):
    mx.export_to_dot(DOTFILE, logits)
    with open(DOTFILE) as f:
        content = f.read()
    return len(re.findall(r"\[label", content))


def kv_len(cache):
    c0 = cache[0]
    return getattr(c0, "offset", -1)


model, tok, md = R.load_engine(model_src)
text = open(prompt_path).read()  # noqa: SIM115
ids = R.encode(tok, text, chat=True)
B("2-LOAD-DONE", "prompt_toks=%d" % len(ids))  # noqa: UP031
cache = make_prompt_cache(model, max_kv_size=None)
logits = model(mx.array([ids]), cache=cache)
mx.eval(logits)
first_token = int(mx.argmax(logits[0, -1]))
B("3-PREFILL-DONE", "first_token=%d kv_len=%d" % (first_token, kv_len(cache)))  # noqa: UP031

# Arm 1: the real step (the base, the r6a class, 30 steps)
B("ARM1-START", "the real step (the base), %d steps" % N_STEPS)  # noqa: UP031
build_walls = []
eval_walls = []
op_counts = []
kv_lens = []
stream = []
for i in range(N_STEPS):
    cur = stream[-1] if stream else first_token
    t0 = time.perf_counter()
    logits = model(mx.array([[cur]]), cache=cache)
    t1 = time.perf_counter()
    # The op count (the export_to_dot [label count, the primitive-op class) -
    # measured in the same run, right after the model call (before the eval,
    # the graph is still unevaluated - calling it after the argmax returns 0,
    # the released graph).
    op_counts.append(op_count(logits))
    mx.eval(logits)
    t2 = time.perf_counter()
    build_walls.append(t1 - t0)
    eval_walls.append(t2 - t1)
    kv_lens.append(kv_len(cache))
    tok = int(mx.argmax(logits[0, -1]))
    stream.append(tok)
bmed = sorted(build_walls)[len(build_walls) // 2]
emed = sorted(eval_walls)[len(eval_walls) // 2]
B("ARM1-BUILD-WALL", "med=%.4f ms/step n=%d" % (bmed * 1000, len(build_walls)))  # noqa: UP031
B("ARM1-EVAL-WALL", "med=%.4f ms/step n=%d" % (emed * 1000, len(eval_walls)))  # noqa: UP031
B(
    "ARM1-OP-COUNT",
    "min=%d max=%d const=%s (the real step, vs the 973)"  # noqa: UP031
    % (min(op_counts), max(op_counts), "yes" if len(set(op_counts)) == 1 else "no"),
)
B("ARM1-KV-LEN", "first=%d last=%d (growing)" % (kv_lens[0], kv_lens[-1]))  # noqa: UP031
B(
    "ARM1-STREAM-SHA",
    hashlib.sha256(",".join(map(str, stream)).encode()).hexdigest()[:16],
)
B("ARM1-STREAM-HEAD", " ".join(map(str, stream[:16])))

# Arm 2: the replay (the both: the arena + the capture + the (d)+(e) fixes,
# the r5a8 class, 30 steps). The MLX_PURE_DEBUG=1 prints the [cap] node
# count (the vacuity test).
B(
    "ARM2-START",
    "the replay (the both: the arena + the capture + the (d)+(e) fixes), %d steps"  # noqa: UP031
    % N_STEPS,
)
mr.decode_arena_begin(512 * 1024 * 1024)
mr.decode_arena_freeze_floor()
B("ARM2-ARENA", "floor=0 high_water=%d" % mr.decode_arena_high_water())  # noqa: UP031
record_logits = None
replay_walls = []
replay_kv_lens = []
stream2 = []
for i in range(N_STEPS):
    cur = stream2[-1] if stream2 else first_token
    mr.decode_arena_reset_to_floor()
    t0 = time.perf_counter()
    if i == 0:
        tid = mx.array([[cur]])
        logits = model(tid, cache=cache)
        ok = mr.decode_capture_begin()
        B("ARM2-CAPTURE-BEGIN", f"ok={ok}")
        if not ok:
            sys.exit(2)
        mx.eval(logits)
        B("ARM2-EVAL-DONE", "the record eval under capture")
        ok = mr.decode_capture_end_record(0)
        B("ARM2-END-RECORD", f"ok={ok}")
        if not ok:
            sys.exit(3)
        record_logits = logits
    elif i > 0:
        mx.array([[cur]])
        ok = mr.decode_capture_replay(0)
        B("ARM2-REPLAY", "step=%d ok=%s" % (i, ok))  # noqa: UP031
        if not ok:
            sys.exit(4)
        logits = record_logits
    t1 = time.perf_counter()
    # The wall is the graph launch (the end_record/replay), NOT the argmax
    # drain (the r5a8 class, apples-to-apples with the r6a eval wall).
    replay_walls.append(t1 - t0)
    replay_kv_lens.append(kv_len(cache))
    tok = int(mx.argmax(logits[0, -1]))
    stream2.append(tok)
rmed = sorted(replay_walls)[len(replay_walls) // 2]
B("ARM2-REPLAY-WALL", "med=%.4f ms/step n=%d" % (rmed * 1000, len(replay_walls)))  # noqa: UP031
B("ARM2-KV-LEN", "first=%d last=%d (frozen)" % (replay_kv_lens[0], replay_kv_lens[-1]))  # noqa: UP031
B(
    "ARM2-STREAM-SHA",
    hashlib.sha256(",".join(map(str, stream2)).encode()).hexdigest()[:16],
)
B("ARM2-STREAM-HEAD", " ".join(map(str, stream2[:16])))
B("ARM2-DONE", "")
