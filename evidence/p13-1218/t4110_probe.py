#!/usr/bin/env python3
"""t4110 DECISIVE TEST (the cloudy 22:5xZ ruling, item 4): the LMHEAD_M
projection (the f32 logits matmul, the 3.8836 ms row) - real work or
absorbed backlog (the queue drain)? 3 arms, one per process, ~20 s of
card, no build:
- Arm A = the projection call only, timed with its OWN device-wide
  completion sync (mx.eval on the projection output - the r12a5 finding:
  the bare mx.synchronize does NOT wait for the enqueued work in this
  ROCm build; the completion sync that waits is the eval of the output),
  30 steps at the decode shape (the (1, 3072) hidden, the kv 978 context
  label), the real f32 vocab table (the tied embed_tokens dequant, the
  2.4 GB class), the warm dcache (the throwaway call absorbs the one-time
  build).
- Arm B = the DUMMY/no-op floor arm in the same session class (the no-op
  call + the completion sync of the already-evaluated fixed array = the
  pure floor: the Python + the empty completion latency).
- Arm C = the same A arm repeated (the scatter control).
PRE-REGISTERED READS (printed before the run):
- A - B lands 3.5-4.2 ms/step -> the row is real work and the decode
  partition stands as shape-plus.
- A - B lands <= 0.6 ms -> the 3.88 ms is absorbed backlog, the "biggest
  item measured" is VOID, and rounds 11-13 collapse to shape only.
Bank all three arm logs with a manifest either way. NO SPEED SENTENCE (the
standing instrument rule).
usage: t4110_probe.py <model> <prompt> <ARM>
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
    "T4110-READS",
    "PRE-REGISTERED (printed before the run): A - B lands 3.5-4.2 ms/step -> the row is real work and the decode partition stands as shape-plus; A - B lands <= 0.6 ms -> the 3.88 ms is absorbed backlog, the 'biggest item measured' is VOID, and rounds 11-13 collapse to shape only. NO third interpretation.",
)

model_src = sys.argv[1]
prompt_path = sys.argv[2]
model, tok, md = R.load_engine(model_src)
B("T4110-LOAD", f"arm={arm} model loaded")

# the projection (the f32_logits class: the real f32 vocab table, the tied
# embed_tokens dequant, the 2.4 GB class)
lm = F32._lm_module(model)
tied = getattr(getattr(lm, "args", None), "tie_word_embeddings", None)
inner = F32._inner(lm)
holder = inner.embed_tokens if tied else lm.lm_head
w_src = holder.weight
w32 = F32._f32_weights(holder, w_src)
mx.eval(w32)
B(
    "T4110-W32",
    "w32 shape={} dtype={} (the real f32 vocab table, the {} holder)".format(
        tuple(w32.shape), w32.dtype, "tied-embed" if tied else "lm_head"
    ),
)

# the fixed decode-shape hidden (the (1, 3072) class, the kv 978 context
# label; the deterministic non-degenerate data, the data branch risk named:
# the [gemm-decide] branch is shape-determined)
np.random.seed(42)
hidden_np = np.random.normal(size=(1, 3072)).astype(np.float32)
hidden = mx.array(hidden_np)
mx.eval(hidden)
hidden_f32 = hidden.astype(mx.float32)
mx.eval(hidden_f32)

# the warmup (the dcache is built by the w32 eval; the throwaway call
# absorbs the one-time projection cost, the steady-state class)
out0 = mx.matmul(hidden_f32, w32.T)
mx.eval(out0)
B("T4110-WARMUP-DONE", "the throwaway projection (the one-time cost absorbed)")

_recs = []
for i in range(N_STEPS):
    t0 = time.perf_counter()
    if arm in ("A", "C"):
        out = mx.matmul(hidden_f32, w32.T)  # the projection call only
    else:
        out = hidden_f32  # the no-op (the already-evaluated fixed array)
    t1 = time.perf_counter()
    mx.eval(
        out
    )  # the OWN device-wide completion sync (the r12a5 class: the bare synchronize does not wait; the eval of the output waits)
    t2 = time.perf_counter()
    _recs.append((t1 - t0, t2 - t1, out))

tot = sum(c + s for c, s, _ in _recs)
call_med = sorted(c for c, s, _ in _recs)[N_STEPS // 2]
sync_med = sorted(s for c, s, _ in _recs)[N_STEPS // 2]
last = _recs[-1][2]
flat = mx.sum(mx.reshape(last, (1, -1))[:, :16])
sha = hashlib.sha256((f"{float(flat):.6f}").encode()).hexdigest()[:16]
B(
    "T4110-RESULT",
    "arm=%s per_step=%.4f ms (total %.2f ms / %d) per_call_median=%.2f us (call %.2f + sync %.2f, the decomposition, the medians) sha=%s (the last-call first-16 sum, the arm determinism check: the A vs C match is the gate; the B is the floor control, no projection output)"  # noqa: UP031
    % (
        arm,
        tot * 1000 / N_STEPS,
        tot * 1000,
        N_STEPS,
        (call_med + sync_med) * 1e6,
        call_med * 1e6,
        sync_med * 1e6,
        sha,
    ),
)
B("T4110-DONE", "")
