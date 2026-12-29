#!/usr/bin/env python3
"""ROUND 15 (cloudy 01:12Z ruling, item 4): the drain question at the
PREFILL shape, 3 arms, one per process, ~1 min of card, no build:
- Arm A = the projection at the PREFILL shape (all 978 positions, the
  (978, 3072) f32 hidden over the real f32 vocab table (200064 x 3072),
  its own device-wide completion sync (the mx.eval of the output - the
  r12a5 finding: the bare mx.synchronize does NOT wait for the enqueued
  work in this ROCm build)).
- Arm B = the projection at the LAST-POSITION shape (1 row, the
  (1, 3072) f32 hidden - the decode shape, the t4110 arm-A class).
- Arm C = the no-op floor (the already-evaluated fixed array + the
  completion sync).
PRE-REGISTERED READS (printed before the run):
- A ~90 ms and B ~4 ms -> the excess is the full-position projection,
  the fix is a work reduction (compute the logits the generation
  actually needs), and the phi4 prefill wall lands ~122 ms, past the 80
  milestone on that face.
- A ~= B -> it is not a positions problem and the table-staging class
  carries the target.
NO third interpretation. The cast row stays UNPRICED (the table is
already f32 - the cast is NOT in A or B). Bank all three arm logs with a
manifest either way. NO SPEED SENTENCE (the standing instrument rule).
usage: r15_probe.py <model> <prompt> <ARM>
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

N_PREFILL = 10
N_DECODE = 30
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
    "R15-READS",
    "PRE-REGISTERED (printed before the run): A ~90 ms and B ~4 ms -> the excess is the full-position projection, the fix is a work reduction (compute the logits the generation actually needs), and the phi4 prefill wall lands ~122 ms, past the 80 milestone on that face; A ~= B -> it is not a positions problem and the table-staging class carries the target. NO third interpretation. The cast row stays UNPRICED (the table is already f32 - the cast is NOT in A or B).",
)

model_src = sys.argv[1]
prompt_path = sys.argv[2]
model, tok, md = R.load_engine(model_src)
B("R15-LOAD", f"arm={arm} model loaded")

# the real f32 vocab table (the tied embed_tokens dequant, the 2.4 GB class)
lm = F32._lm_module(model)
tied = getattr(getattr(lm, "args", None), "tie_word_embeddings", None)
inner = F32._inner(lm)
holder = inner.embed_tokens if tied else lm.lm_head
w_src = holder.weight
w32 = F32._f32_weights(holder, w_src)
mx.eval(w32)
vocab, hidden_dim = int(w32.shape[0]), int(w32.shape[1])
table_bytes = vocab * hidden_dim * 4
floor_ms = table_bytes / 1.79e12 * 1000
B(
    "R15-W32",
    "arm=%s w32 shape=(%d, %d) dtype=%s (the real f32 vocab table, the %s holder) table_GB=%.2f byte_floor_ms=%.3f (the cast UNPRICED - the table is already f32 in A and B)"  # noqa: UP031
    % (
        arm,
        vocab,
        hidden_dim,
        w32.dtype,
        "tied-embed" if tied else "lm_head",
        table_bytes / 1e9,
        floor_ms,
    ),
)

# the deterministic non-degenerate fixed inputs (the seed-42 class, the
# data branch risk named: the [gemm-decide] branch is shape-determined)
np.random.seed(42)
hid_prefill = mx.array(np.random.normal(size=(978, hidden_dim)).astype(np.float32))
hid_last = mx.array(np.random.normal(size=(1, hidden_dim)).astype(np.float32))
mx.eval(hid_prefill)
mx.eval(hid_last)
hid_prefill_f32 = hid_prefill.astype(mx.float32)
hid_last_f32 = hid_last.astype(mx.float32)
mx.eval(hid_prefill_f32)
mx.eval(hid_last_f32)

# the warmup (the dcache is built by the w32 eval; the throwaway calls
# absorb the one-time cost, the steady-state class)
mx.eval(mx.matmul(hid_prefill_f32, w32.T))
mx.eval(mx.matmul(hid_last_f32, w32.T))
B("R15-WARMUP-DONE", "the throwaway projections (the one-time costs absorbed)")

_recs = []
if arm == "A":
    n = N_PREFILL
    for i in range(n):
        t0 = time.perf_counter()
        out = mx.matmul(
            hid_prefill_f32, w32.T
        )  # the projection at the PREFILL shape (all 978 positions)
        t1 = time.perf_counter()
        mx.eval(out)  # its own device-wide completion sync (the r12a5 class)
        t2 = time.perf_counter()
        _recs.append((t1 - t0, t2 - t1, out))
elif arm == "B":
    n = N_DECODE
    for i in range(n):
        t0 = time.perf_counter()
        out = mx.matmul(
            hid_last_f32, w32.T
        )  # the projection at the LAST-POSITION shape (1 row)
        t1 = time.perf_counter()
        mx.eval(out)
        t2 = time.perf_counter()
        _recs.append((t1 - t0, t2 - t1, out))
else:
    n = N_DECODE
    for i in range(n):
        t0 = time.perf_counter()
        out = hid_last_f32  # the no-op (the already-evaluated fixed array)
        t1 = time.perf_counter()
        mx.eval(out)
        t2 = time.perf_counter()
        _recs.append((t1 - t0, t2 - t1, out))

tot = sum(c + s for c, s, _ in _recs)
call_med = sorted(c for c, s, _ in _recs)[n // 2]
sync_med = sorted(s for c, s, _ in _recs)[n // 2]
last = _recs[-1][2]
flat = mx.sum(mx.reshape(last, (1, -1))[:, :16])
sha = hashlib.sha256((f"{float(flat):.6f}").encode()).hexdigest()[:16]
B(
    "R15-RESULT",
    "arm=%s per_call=%.4f ms (total %.2f ms / %d) per_call_median=%.2f us (call %.2f + sync %.2f, the decomposition, the medians) sha=%s (the last-call first-16 sum; the A and B are different shapes by design - the comparison is the pre-registered read, the C is the floor control)"  # noqa: UP031
    % (
        arm,
        tot * 1000 / n,
        tot * 1000,
        n,
        (call_med + sync_med) * 1e6,
        call_med * 1e6,
        sync_med * 1e6,
        sha,
    ),
)
B("R15-DONE", "")
