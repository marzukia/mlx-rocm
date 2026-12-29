#!/usr/bin/env python3
"""P13.2b round 8 (the cloudy ROUND 7 ruling: the 191x is STRUCK by the
banked log's own timestamps - the r7a2 0.0755 ms/step timed the replay
CALL ONLY (the graph launch, the argmax excluded); the log's per-line
clock shows 30 replays consuming 355 ms = 11.8 ms/step, a metronomic
~12 ms between consecutive replay stamps, vs ARM1's honest 17.4 ms/step
in-session. The dispatch-tax story dies: the GPU work behind a replayed
step costs ~12 ms, our per-kernel GPU cost (~20 us) is comparable to the
reference's per-op average. The 11.8 ms candidate (his hypothesis,
unproven, not banked as fact): the recorded logits array is re-evaluated
when the loop derives the next token from it (the recorded array is not
marked evaluated, so the eval re-runs the work) - or the drain lands there.

ROUND 8 SPEC (his item 5, one session, ~60 s, ONE wheel, one dir, START
inside): BOTH ARMS report the WHOLE-STEP CADENCE the same way - time from
the start of step N to the start of step N+1, every step, the median +
the total/step-count printed side by side, plus the sub-region prints
(the replay call / the eval / the token derivation). ARM1 and ARM2 both.
GATE, pre-registered (his item 5): an arm's sub-regions must sum to
within 10% of its own whole-step cadence, or the accounting is broken and
the run yields no comparison.

THE DECISION TREE (his item 6, written before the number): (1) ARM2
whole-step cadence materially faster than ARM1 -> the frozen-index design
gap becomes the campaign target (the reference ships that machinery; it
also has to absorb the measured +6.35 ms/step pool debt). (2) Cadences
comparable -> the capture path is CLOSED with this measurement as the
record, and the campaign moves to KERNEL EFFICIENCY of the small ops (the
~20 us/kernel class vs the reference's mix) - a structural code target,
not dispatch. (3) Accounting fails the 10% sum -> instrument fix first,
no ruling on the numbers.

THE ACCOUNTING (per arm, per iteration i): t_start[i] at the top of the
iteration; the sub-regions (build + eval + argmax for ARM1; replay/record
+ argmax for ARM2) timed as t_work[i] - t_start[i]; the whole-step
cadence[i] = t_start[i+1] - t_start[i] (i in 0..N-2). The 10% gate:
|subregion_total - whole_step_total| / whole_step_total <= 0.10, where
whole_step_total = the last t_work - the first t_start (the whole arm)
and subregion_total = the sum of the per-iteration work regions. The
ARM2 comparison cadence excludes the record iteration (i=0, a different
workload: the capture + the record eval + the end_record).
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
N_STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 30


def B(tag, msg):
    now = datetime.now(UTC)
    print(
        "B-%s %s ts=%s.%03d"  # noqa: UP031
        % (tag, msg, now.strftime("%H:%M:%S"), now.microsecond // 1000),
        flush=True,
    )


def kv_len(cache):
    c0 = cache[0]
    return getattr(c0, "offset", -1)


def med(xs):
    s = sorted(xs)
    return s[len(s) // 2]


import re


# the node count the replay submits per launch (the [cap] value, the captured
# graph's node count, the gap: graph replay vs eager re-dispatch). The [cap]
# captured N nodes line is printed by the wheel (MLX_PURE_DEBUG=1) at
# end_record via a C fprintf(stderr) - a sys.stderr redirect does not catch
# it, so the fd 2 is redirected to a pipe around the call.
def _cap_stderr(call):
    saved = os.dup(2)
    r, w = os.pipe()
    os.dup2(w, 2)
    os.close(w)
    try:
        ret = call()
    finally:
        os.dup2(saved, 2)
        os.close(saved)
    chunks = []
    while True:
        data = os.read(r, 65536)
        if not data:
            break
        chunks.append(data)
    os.close(r)
    out = b"".join(chunks).decode("utf-8", "replace")
    m = re.search(r"\[cap\] captured (\d+) nodes", out)
    return ret, (int(m.group(1)) if m else None)


model, tok, md = R.load_engine(model_src)
text = open(prompt_path).read()  # noqa: SIM115
ids = R.encode(tok, text, chat=True)
B("0-START", "round 8 the whole-step cadence, steps=%d" % N_STEPS)  # noqa: UP031
cache = make_prompt_cache(model, max_kv_size=None)
logits = model(mx.array([ids]), cache=cache)
mx.eval(logits)
first_token = int(mx.argmax(logits[0, -1]))
B("3-PREFILL-DONE", "first_token=%d kv_len=%d" % (first_token, kv_len(cache)))  # noqa: UP031

# ---- ARM2 FIRST (the swap, the cope-check ordered test): the replay (the
# both: the arena + the capture + the (d)+(e) fixes, the r5a8 class,
# N_STEPS steps: 1 record + N_STEPS-1 replays). The node count the replay
# submits per launch is printed inside the replay arm (the [cap] value,
# the captured graph's node count, the gap: does the replay submit the
# graph or re-dispatch eagerly) ----
B(
    "ARM2-START",
    "the replay (the both: the arena + the capture + the (d)+(e) fixes), %d steps (FIRST, the swap)"  # noqa: UP031
    % N_STEPS,
)
mr.decode_arena_begin(512 * 1024 * 1024)
mr.decode_arena_freeze_floor()
B("ARM2-ARENA", "floor=0 high_water=%d" % mr.decode_arena_high_water())  # noqa: UP031
t_start2 = []
t_work2 = []
replay_w, argmax_w2 = [], []
kv_lens2 = []
stream2 = []
record_logits = None
cap_nodes = None
for i in range(N_STEPS):
    cur = stream2[-1] if stream2 else first_token
    t0 = time.perf_counter()
    t_start2.append(t0)
    t_a = time.perf_counter()
    if i == 0:
        tid = mx.array([[cur]])
        logits = model(tid, cache=cache)
        ok = mr.decode_capture_begin()
        B("ARM2-CAPTURE-BEGIN", f"ok={ok}")
        if not ok:
            sys.exit(2)
        mx.eval(logits)
        # capture the [cap] node count (the wheel prints it to fd 2 at end_record)
        ok, cap_nodes = _cap_stderr(lambda: mr.decode_capture_end_record(0))
        B(
            "ARM2-END-RECAP",
            f"ok={ok} cap_nodes={cap_nodes} (the [cap] value, the captured graph's node count)",
        )
        if not ok:
            sys.exit(3)
        record_logits = logits
    else:
        mx.array([[cur]])
        ok = mr.decode_capture_replay(0)
        if not ok:
            sys.exit(4)
        logits = record_logits
        # the node count the replay submits per launch (the [cap] value, the
        # captured graph's node count, the gap: graph replay vs eager re-dispatch)
        B(
            "ARM2-REPLAY-NODES",
            "launch=%d nodes_submitted=%s (the [cap] value, the captured graph's node count)"  # noqa: UP031
            % (i, cap_nodes),
        )
    t_b = time.perf_counter()
    tok_i = int(
        mx.argmax(logits[0, -1])
    )  # token derivation (the argmax drain - the 11.8 ms candidate)
    t_c = time.perf_counter()
    t_work2.append(t_c)
    if i > 0:
        replay_w.append(t_b - t_a)
    argmax_w2.append(t_c - t_b)
    kv_lens2.append(kv_len(cache))
    stream2.append(tok_i)
arm2_wall = t_work2[-1] - t_start2[0]
arm2_sub = sum(t_work2[i] - t_start2[i] for i in range(N_STEPS))
# the comparison cadence: the replay steps only (exclude the record i=0)
arm2_cad = [t_start2[i + 1] - t_start2[i] for i in range(1, N_STEPS - 1)]
B(
    "ARM2-WHOLE-STEP-CADENCE",
    "med=%.4f ms/step n=%d (the replay steps, the record i=0 excluded)"  # noqa: UP031
    % (med(arm2_cad) * 1000, len(arm2_cad)),
)
B(
    "ARM2-TOTAL",
    "wall=%.2f ms total_per_step=%.4f ms n=%d (the whole arm, the record included)"  # noqa: UP031
    % (arm2_wall * 1000, arm2_wall * 1000 / N_STEPS, N_STEPS),
)
B(
    "ARM2-SUB-REGIONS",
    f"replay_med={med(replay_w) * 1000:.4f} argmax_med={med(argmax_w2) * 1000:.4f} ms/step (the sum vs the whole-step)",
)
B(
    "ARM2-GATE",
    f"subregion_total={arm2_sub * 1000:.2f} whole_step_total={arm2_wall * 1000:.2f} dev={abs(arm2_sub - arm2_wall) / arm2_wall * 100:.1f}% (the 10% gate: within = the accounting holds)",
)
B("ARM2-KV-LEN", "first=%d last=%d (frozen)" % (kv_lens2[0], kv_lens2[-1]))  # noqa: UP031
B(
    "ARM2-STREAM-SHA",
    hashlib.sha256(",".join(map(str, stream2)).encode()).hexdigest()[:16],
)
B("ARM2-STREAM-HEAD", " ".join(map(str, stream2[:16])))

# ---- ARM1 SECOND (the swap): the real step (the base, the r6a class, N_STEPS steps) ----
B("ARM1-START", "the real step (the base), %d steps (SECOND, the swap)" % N_STEPS)  # noqa: UP031
t_start = []
t_work = []
build_w, eval_w, argmax_w = [], [], []
kv_lens = []
stream = []
for i in range(N_STEPS):
    cur = (
        stream[-1] if stream else stream2[-1]
    )  # continue from the ARM2 stream (the swap)
    t0 = time.perf_counter()
    t_start.append(t0)
    t_a = time.perf_counter()
    logits = model(
        mx.array([[cur]]), cache=cache
    )  # build (the graph construction, the CPU side)
    t_b = time.perf_counter()
    mx.eval(logits)  # eval (the GPU completion)
    t_c = time.perf_counter()
    tok_i = int(mx.argmax(logits[0, -1]))  # token derivation (the argmax drain)
    t_d = time.perf_counter()
    t_work.append(t_d)
    build_w.append(t_b - t_a)
    eval_w.append(t_c - t_b)
    argmax_w.append(t_d - t_c)
    kv_lens.append(kv_len(cache))
    stream.append(tok_i)
arm1_wall = t_work[-1] - t_start[0]
arm1_sub = sum(b + e + a for b, e, a in zip(build_w, eval_w, argmax_w))
arm1_cad = [t_start[i + 1] - t_start[i] for i in range(N_STEPS - 1)]
B(
    "ARM1-WHOLE-STEP-CADENCE",
    "med=%.4f ms/step n=%d (the start-of-step-N to start-of-step-N+1)"  # noqa: UP031
    % (med(arm1_cad) * 1000, len(arm1_cad)),
)
B(
    "ARM1-TOTAL",
    "wall=%.2f ms total_per_step=%.4f ms n=%d"  # noqa: UP031
    % (arm1_wall * 1000, arm1_wall * 1000 / N_STEPS, N_STEPS),
)
B(
    "ARM1-SUB-REGIONS",
    f"build_med={med(build_w) * 1000:.4f} eval_med={med(eval_w) * 1000:.4f} argmax_med={med(argmax_w) * 1000:.4f} ms/step (the sum vs the whole-step)",
)
B(
    "ARM1-GATE",
    f"subregion_total={arm1_sub * 1000:.2f} whole_step_total={arm1_wall * 1000:.2f} dev={abs(arm1_sub - arm1_wall) / arm1_wall * 100:.1f}% (the 10% gate: within = the accounting holds)",
)
B("ARM1-KV-LEN", "first=%d last=%d (growing)" % (kv_lens[0], kv_lens[-1]))  # noqa: UP031
B(
    "ARM1-STREAM-SHA",
    hashlib.sha256(",".join(map(str, stream)).encode()).hexdigest()[:16],
)
B("ARM1-STREAM-HEAD", " ".join(map(str, stream[:16])))
# the delta (the cope-check pre-registered read: the medians + the totals, both statistics)
arm1_med = med(arm1_cad) * 1000
arm2_med = med(arm2_cad) * 1000
arm1_tot = arm1_wall * 1000 / N_STEPS
arm2_tot = arm2_wall * 1000 / N_STEPS
B(
    "DELTA",
    f"medians: ARM1={arm1_med:.4f} ARM2={arm2_med:.4f} delta={arm1_med - arm2_med:.4f} ms/step; totals: ARM1={arm1_tot:.4f} ARM2={arm2_tot:.4f} delta={arm1_tot - arm2_tot:.4f} ms/step (the pre-registered read: ~1.2 medians / ~2.5 totals; the 5% bar = 0.674 ms/step)",
)
B("8-DONE", "")
