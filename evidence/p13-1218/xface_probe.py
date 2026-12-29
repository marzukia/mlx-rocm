#!/usr/bin/env python3
"""CROSS-FACE projection reality test (cloudy 01:00Z order item 2): the
same A/B/C projection test as the t4110 decisive test, on gemma-4-e4b +
nemotron-e4b (the two worst writers, the 671M-param tables) with
mistral-7b as the control. One arm per process, the in-session floor
(arm B) is the per-process control (the standing instrument rule: every
arm session runs its own control arm).
- Arm A = the projection call only, timed with its OWN device-wide
  completion sync (mx.eval on the projection output - the r12a5 finding:
  the bare mx.synchronize does NOT wait for the enqueued work in this
  ROCm build), 30 steps at the decode shape (the (1, hidden) hidden,
  the real f32 vocab table (the tied embed_tokens dequant OR the lm_head
  dequant, the per-face holder), the warm dcache (the throwaway call
  absorbs the one-time build).
- Arm B = the DUMMY/no-op floor arm in the same session class (the no-op
  call + the completion sync of the already-evaluated fixed array = the
  pure floor: the Python + the empty completion latency).
- Arm C = the same A arm repeated (the scatter control).
MECHANISM NOTE (the cloudy 01:00Z refinement): arm A uses an
already-float32 table, so the CAST is NOT in A - A alone reproduces the
row (the phi4 class: 3.9624 vs 3.8836, 2.0% apart). The cost is the
VOCAB READ AT FLOAT32 WIDTH (the table bytes per token at the ~1.79
TB/s byte floor, printed per face); the cast row stays UNPRICED (it is
not folded into any figure here).
PRE-REGISTERED READS (printed before the run): per face,
- A - B >= 0.6 ms/step -> the projection row on that face is REAL WORK;
- A - B <= 0.6 ms/step -> the row is ABSORBED BACKLOG on that face
  (the row is VOID on that face);
- the A vs C sha match + the scatter < 5% is the gate.
Bank all arm logs with a manifest either way. NO SPEED SENTENCE (the
standing instrument rule).
usage: xface_probe.py <model_id> <model_src> <ARM>
"""

import hashlib
import os
import sys
import time
from datetime import UTC, datetime

os.chdir(os.path.expanduser("~/mlx-rocm"))
sys.path.insert(0, "harness")
import f32_logits as F32
import mlx.core as mx
import numpy as np
import run as R

N_STEPS = 30
model_id = sys.argv[1]
model_src = sys.argv[2]
arm = sys.argv[3]
assert arm in ("A", "B", "C"), "ARM must be A | B | C"


def B(tag, msg):
    now = datetime.now(UTC)
    print(
        "B-%s %s ts=%s.%03d"  # noqa: UP031
        % (tag, msg, now.strftime("%H:%M:%S"), now.microsecond // 1000),
        flush=True,
    )


B(
    "XFACE-READS",
    "PRE-REGISTERED (printed before the run): per face, A - B >= 0.6 ms/step -> the projection row on that face is REAL WORK; A - B <= 0.6 ms/step -> the row is ABSORBED BACKLOG on that face (the row is VOID on that face); the A vs C sha match + the scatter < 5% is the gate. The byte floor (the table GB at ~1.79 TB/s) is printed per face; the excess = A - B - the floor. The cast row stays UNPRICED (the table is already f32 in arm A - the cast is NOT in A, the mechanism note, the cloudy 01:00Z refinement).",
)

model, tok, md = R.load_engine(model_src)
B("XFACE-LOAD", f"arm={arm} face={model_id} model loaded")

# the projection (the f32_logits class: the real f32 vocab table, the
# per-face holder (the tied embed_tokens OR the lm_head))
lm = F32._lm_module(model)
tied = getattr(getattr(lm, "args", None), "tie_word_embeddings", None)
inner = F32._inner(lm)
holder = inner.embed_tokens if tied else lm.lm_head
w_src = holder.weight
w32 = F32._f32_weights(holder, w_src)
mx.eval(w32)
vocab, hidden = int(w32.shape[0]), int(w32.shape[1])
table_bytes = vocab * hidden * 4
floor_ms = table_bytes / 1.79e12 * 1000
B(
    "XFACE-W32",
    "arm=%s w32 shape=(%d, %d) dtype=%s (the real f32 vocab table, the %s holder) table_GB=%.2f byte_floor_ms=%.3f (the vocab read at f32 width at ~1.79 TB/s, the cast UNPRICED - the table is already f32 in arm A)"  # noqa: UP031
    % (
        arm,
        vocab,
        hidden,
        w32.dtype,
        "tied-embed" if tied else "lm_head",
        table_bytes / 1e9,
        floor_ms,
    ),
)

# the fixed decode-shape hidden (the (1, hidden) class; the deterministic
# non-degenerate data, the data branch risk named: the [gemm-decide]
# branch is shape-determined)
np.random.seed(42)
hidden_np = np.random.normal(size=(1, hidden)).astype(np.float32)
hidden = mx.array(hidden_np)
mx.eval(hidden)
hidden_f32 = hidden.astype(mx.float32)
mx.eval(hidden_f32)

# the warmup (the dcache is built by the w32 eval; the throwaway call
# absorbs the one-time projection cost, the steady-state class)
out0 = mx.matmul(hidden_f32, w32.T)
mx.eval(out0)
B("XFACE-WARMUP-DONE", "the throwaway projection (the one-time cost absorbed)")

_recs = []
for i in range(N_STEPS):
    t0 = time.perf_counter()
    if arm in ("A", "C"):
        out = mx.matmul(hidden_f32, w32.T)  # the projection call only
    else:
        out = hidden_f32  # the no-op (the already-evaluated fixed array)
    t1 = time.perf_counter()
    mx.eval(out)  # the OWN device-wide completion sync (the r12a5 class)
    t2 = time.perf_counter()
    _recs.append((t1 - t0, t2 - t1, out))

tot = sum(c + s for c, s, _ in _recs)
call_med = sorted(c for c, s, _ in _recs)[N_STEPS // 2]
sync_med = sorted(s for c, s, _ in _recs)[N_STEPS // 2]
last = _recs[-1][2]
flat = mx.sum(mx.reshape(last, (1, -1))[:, :16])
sha = hashlib.sha256((f"{float(flat):.6f}").encode()).hexdigest()[:16]
B(
    "XFACE-RESULT",
    "arm=%s face=%s per_step=%.4f ms (total %.2f ms / %d) per_call_median=%.2f us (call %.2f + sync %.2f, the decomposition, the medians) sha=%s (the last-call first-16 sum, the arm determinism check: the A vs C match is the gate; the B is the floor control, no projection output)"  # noqa: UP031
    % (
        arm,
        model_id,
        tot * 1000 / N_STEPS,
        tot * 1000,
        N_STEPS,
        (call_med + sync_med) * 1e6,
        call_med * 1e6,
        sync_med * 1e6,
        sha,
    ),
)
B("XFACE-DONE", "")
