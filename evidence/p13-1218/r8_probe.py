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
import os, sys, time, hashlib
from datetime import datetime, timezone
os.chdir(os.path.expanduser("~/mlx-rocm"))
sys.path.insert(0, "harness")
import run as R
import mlx.core as mx
from mlx.core import rocm as mr
from mlx_lm.generate import make_prompt_cache

model_src = sys.argv[1]
prompt_path = sys.argv[2]
N_STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 30

def B(tag, msg):
    now = datetime.now(timezone.utc)
    print("B-%s %s ts=%s.%03d" % (tag, msg, now.strftime("%H:%M:%S"), now.microsecond // 1000), flush=True)

def kv_len(cache):
    c0 = cache[0]
    return getattr(c0, "offset", -1)

def med(xs):
    s = sorted(xs)
    return s[len(s) // 2]

model, tok, md = R.load_engine(model_src)
text = open(prompt_path).read()
ids = R.encode(tok, text, chat=True)
B("0-START", "round 8 the whole-step cadence, steps=%d" % N_STEPS)
cache = make_prompt_cache(model, max_kv_size=None)
logits = model(mx.array([ids]), cache=cache)
mx.eval(logits)
first_token = int(mx.argmax(logits[0, -1]))
B("3-PREFILL-DONE", "first_token=%d kv_len=%d" % (first_token, kv_len(cache)))

# ---- ARM1: the real step (the base, the r6a class, N_STEPS steps) ----
B("ARM1-START", "the real step (the base), %d steps" % N_STEPS)
t_start = []
t_work = []
build_w, eval_w, argmax_w = [], [], []
kv_lens = []
stream = []
for i in range(N_STEPS):
    cur = stream[-1] if stream else first_token
    t0 = time.perf_counter()
    t_start.append(t0)
    t_a = time.perf_counter()
    logits = model(mx.array([[cur]]), cache=cache)   # build (the graph construction, the CPU side)
    t_b = time.perf_counter()
    mx.eval(logits)                                  # eval (the GPU completion)
    t_c = time.perf_counter()
    tok_i = int(mx.argmax(logits[0, -1]))            # token derivation (the argmax drain)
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
B("ARM1-WHOLE-STEP-CADENCE", "med=%.4f ms/step n=%d (the start-of-step-N to start-of-step-N+1)" % (med(arm1_cad) * 1000, len(arm1_cad)))
B("ARM1-TOTAL", "wall=%.2f ms total_per_step=%.4f ms n=%d" % (arm1_wall * 1000, arm1_wall * 1000 / N_STEPS, N_STEPS))
B("ARM1-SUB-REGIONS", "build_med=%.4f eval_med=%.4f argmax_med=%.4f ms/step (the sum vs the whole-step)" % (med(build_w) * 1000, med(eval_w) * 1000, med(argmax_w) * 1000))
B("ARM1-GATE", "subregion_total=%.2f whole_step_total=%.2f dev=%.1f%% (the 10%% gate: within = the accounting holds)" % (arm1_sub * 1000, arm1_wall * 1000, abs(arm1_sub - arm1_wall) / arm1_wall * 100))
B("ARM1-KV-LEN", "first=%d last=%d (growing)" % (kv_lens[0], kv_lens[-1]))
B("ARM1-STREAM-SHA", hashlib.sha256(",".join(map(str, stream)).encode()).hexdigest()[:16])
B("ARM1-STREAM-HEAD", " ".join(map(str, stream[:16])))

# ---- ARM2: the replay (the both: the arena + the capture + the (d)+(e)
# fixes, the r5a8 class, N_STEPS steps: 1 record + N_STEPS-1 replays) ----
B("ARM2-START", "the replay (the both: the arena + the capture + the (d)+(e) fixes), %d steps" % N_STEPS)
mr.decode_arena_begin(512 * 1024 * 1024)
mr.decode_arena_freeze_floor()
B("ARM2-ARENA", "floor=0 high_water=%d" % mr.decode_arena_high_water())
t_start2 = []
t_work2 = []
replay_w, argmax_w2 = [], []
kv_lens2 = []
stream2 = []
record_logits = None
for i in range(N_STEPS):
    cur = stream2[-1] if stream2 else first_token
    t0 = time.perf_counter()
    t_start2.append(t0)
    t_a = time.perf_counter()
    if i == 0:
        tid = mx.array([[cur]])
        logits = model(tid, cache=cache)
        ok = mr.decode_capture_begin()
        B("ARM2-CAPTURE-BEGIN", "ok=%s" % ok)
        if not ok:
            sys.exit(2)
        mx.eval(logits)
        ok = mr.decode_capture_end_record(0)
        B("ARM2-END-RECORD", "ok=%s" % ok)
        if not ok:
            sys.exit(3)
        record_logits = logits
    else:
        mx.array([[cur]])
        ok = mr.decode_capture_replay(0)
        if not ok:
            sys.exit(4)
        logits = record_logits
    t_b = time.perf_counter()
    tok_i = int(mx.argmax(logits[0, -1]))            # token derivation (the argmax drain - the 11.8 ms candidate)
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
B("ARM2-WHOLE-STEP-CADENCE", "med=%.4f ms/step n=%d (the replay steps, the record i=0 excluded)" % (med(arm2_cad) * 1000, len(arm2_cad)))
B("ARM2-TOTAL", "wall=%.2f ms total_per_step=%.4f ms n=%d (the whole arm, the record included)" % (arm2_wall * 1000, arm2_wall * 1000 / N_STEPS, N_STEPS))
B("ARM2-SUB-REGIONS", "replay_med=%.4f argmax_med=%.4f ms/step (the sum vs the whole-step)" % (med(replay_w) * 1000, med(argmax_w2) * 1000))
B("ARM2-GATE", "subregion_total=%.2f whole_step_total=%.2f dev=%.1f%% (the 10%% gate: within = the accounting holds)" % (arm2_sub * 1000, arm2_wall * 1000, abs(arm2_sub - arm2_wall) / arm2_wall * 100))
B("ARM2-KV-LEN", "first=%d last=%d (frozen)" % (kv_lens2[0], kv_lens2[-1]))
B("ARM2-STREAM-SHA", hashlib.sha256(",".join(map(str, stream2)).encode()).hexdigest()[:16])
B("ARM2-STREAM-HEAD", " ".join(map(str, stream2[:16])))
B("8-DONE", "")
