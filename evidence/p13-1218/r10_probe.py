#!/usr/bin/env python3
"""P13.2b round 10 (the coverage audit, the cloudy ROUND 9 ruling item 4,
cheap and decisive, one session, ~2 min, no build): enumerate what the
instrument did NOT wrap - the ops in the 583 measured launches vs the 387
it saw (r9a1), by class, from the same run's export_to_dot (the measured
counter, the same wheel/session) + the [cap] node count (the same run's
captured graph, the measured launch counter). One face (phi4-mini).

THE METHOD: N real decode steps, each exported via mx.export_to_dot
(the per-label histogram, the measured primitive-op class, the r6a 973
class, const per step), the per-label counts printed in full (the raw
histogram, the integrity rule - both the raw + the mapped class). The
no-launch class (the views: transpose/reshape/split/broadcast/squeeze/
flatten/unflatten) is named per label; the remainder = the launch class
(the 583 class). The [cap] node count is captured in the same session
(after the steps, the arena armed for the capture only - the dot steps
are arena-free), so the measured launch counter rides the same wheel /
session as the histogram.

THE TWO READS (the cloudy pre-registration, applied at the terminal,
not here): if the missing ops (the 583 measured - the 387 wrapped =
196/step) are the small classes (elementwise / kv / view), the rest share
is UNDERSTATED and the ROPE-class work is not the largest item; if the
missing ops are large (matmul / attention), the shape flips and the
attention / gemm shares move.
"""

import hashlib
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime

os.chdir(os.path.expanduser("~/mlx-rocm"))
sys.path.insert(0, "harness")
import mlx.core as mx
import run as R
from mlx.core import rocm as mr
from mlx_lm.generate import make_prompt_cache

model_src = sys.argv[1]
prompt_path = sys.argv[2]
N_STEPS = 5


def B(tag, msg):
    now = datetime.now(UTC)
    print(
        "B-%s %s ts=%s.%03d"  # noqa: UP031
        % (tag, msg, now.strftime("%H:%M:%S"), now.microsecond // 1000),
        flush=True,
    )


def _cap_stderr(call):
    # the [cap] line is a C fprintf(stderr) in the wheel (MLX_PURE_DEBUG=1)
    # - a sys.stderr redirect does not catch it; fd 2 is redirected to a
    # pipe around the call; returns (ret, the [cap] node count or None).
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


DOTFILE = "/tmp/p132b/r10a1/step%d.dot"

model, tok, md = R.load_engine(model_src)
text = open(prompt_path).read()  # noqa: SIM115
ids = R.encode(tok, text, chat=True)
B(
    "0-START",
    "round 10 the coverage audit (the unwrapped ops, by class, the measured dot counter + the [cap] counter, the same wheel/session), steps=%d"  # noqa: UP031
    % N_STEPS,
)
cache = make_prompt_cache(model, max_kv_size=None)
logits = model(mx.array([ids]), cache=cache)
mx.eval(logits)
first_token = int(mx.argmax(logits[0, -1]))
B("3-PREFILL-DONE", "first_token=%d" % first_token)  # noqa: UP031

histograms = []
stream = []
for i in range(N_STEPS):
    cur = stream[-1] if stream else first_token
    logits = model(mx.array([[cur]]), cache=cache)
    mx.export_to_dot(DOTFILE % i, logits)
    with open(DOTFILE % i) as f:
        content = f.read()
    labels = re.findall(r"label =\"([^\"]*)\"", content)
    histograms.append(Counter(labels))
    mx.eval(logits)
    stream.append(int(mx.argmax(logits[0, -1])))
B("STREAM-SHA", hashlib.sha256(",".join(map(str, stream)).encode()).hexdigest()[:16])
B("STREAM-HEAD", " ".join(map(str, stream)))

# the per-label histogram (the measured primitive-op class, the median over
# the N steps; the const check; the full raw list)
per_label = defaultdict(list)
for h in histograms:
    for lab, n in h.items():
        per_label[lab].append(n)
rows = []
for lab, ns in per_label.items():
    ns.sort()
    rows.append((ns[len(ns) // 2], lab, min(ns) == max(ns)))
rows.sort(key=lambda r: (-r[0], r[1]))
tot_min = min(sum(h.values()) for h in histograms)
tot_max = max(sum(h.values()) for h in histograms)
B(
    "DOT-TOTAL",
    "steps=%d total_ops_per_step min=%d max=%d const=%s (the r6a 973 class, the measured dot counter)"  # noqa: UP031
    % (N_STEPS, tot_min, tot_max, "yes" if tot_min == tot_max else "NO"),
)
B(
    "DOT-HIST-START",
    "the per-label histogram (the raw, the measured, the median over %d steps; count label const)"  # noqa: UP031
    % N_STEPS,
)
for med, lab, const in rows:
    B("DOT-LABEL", "%d %s const=%s" % (med, lab, const))  # noqa: UP031
B("DOT-HIST-DONE", "distinct_labels=%d" % len(rows))  # noqa: UP031

# the class mapping (printed alongside the raw histogram - both, the
# integrity rule): the no-launch class (the views) vs the launch class
NO_LAUNCH = {
    "Transpose",
    "Reshape",
    "Split",
    "Broadcast",
    "Squeeze",
    "Flatten",
    "Unflatten",
}
B(
    "MAPPING-START",
    "the class mapping (the no-launch views named per label; the remainder = the launch class; the provenance: the measured dot labels, the same wheel/session)",
)
launch_total = 0
no_launch_total = 0
for med, lab, const in rows:
    if lab in NO_LAUNCH:
        no_launch_total += med
        B("MAP-NOLAUNCH", "%d %s" % (med, lab))  # noqa: UP031
    else:
        launch_total += med
        B("MAP-LAUNCH", "%d %s" % (med, lab))  # noqa: UP031
B(
    "MAPPING-DONE",
    "no_launch=%d launch_class=%d (vs the [cap] measured counter below; the r7a2 vacuity class: 973 - 390 = 583)"  # noqa: UP031
    % (no_launch_total, launch_total),
)

# the measured launch counter (the [cap] node count, the same wheel/session;
# the capture runs AFTER the dot steps, the arena armed for the capture
# only - the dot steps are arena-free)
B(
    "CAPTURE-START",
    "the measured launch counter (the [cap] node count, the same wheel/session)",
)
mr.decode_arena_begin(512 * 1024 * 1024)
mr.decode_arena_freeze_floor()
B("CAPTURE-ARENA", "floor=0 high_water=%d" % mr.decode_arena_high_water())  # noqa: UP031
cur = stream[-1]
cap_logits = model(mx.array([[cur]]), cache=cache)
ok = mr.decode_capture_begin()
B("CAPTURE-BEGIN", f"ok={ok}")
if not ok:
    sys.exit(2)
mx.eval(cap_logits)
ok, cap_nodes = _cap_stderr(lambda: mr.decode_capture_end_record(0))
B(
    "CAPTURE-RECORD",
    f"ok={ok} cap_nodes={cap_nodes} (the [cap] value, the measured launch counter)",
)
if not ok:
    sys.exit(3)

# the gap arithmetic (the r9a1 wrapped counts, the banked, the same wheel
# class - the provenance named: the r9a1 session, the so 7d405d81):
WRAPPED = {
    "GEMM": 128,
    "ATTN": 32,
    "ROPE": 64,
    "RMSNORM": 65,
    "ADD": 64,
    "KVWRITE": 32,
    "EMBED": 1,
    "ARGMAX": 1,
}
B(
    "GAP",
    "wrapped_total=%d (the r9a1 banked, the same wheel class) measured_launch=%s gap=%s (the unwrapped launches, by class below)"  # noqa: UP031
    % (
        sum(WRAPPED.values()),
        cap_nodes,
        (cap_nodes - sum(WRAPPED.values()) if cap_nodes else "?"),
    ),
)
B("10-DONE", "")
