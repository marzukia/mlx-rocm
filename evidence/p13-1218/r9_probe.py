#!/usr/bin/env python3
"""P13.2b round 9 (the cloudy ROUND 8 ruling item 5, the ACK: the next and
only ordered work): OUR per-class time budget for the decode step, produced
with the k=1 serialized instrument we already built and proved on the
reference (P10/P11) - the same protocol, applied to us. One session, one
face (phi4-mini), no fix work.

THE PROTOCOL (the P10/P11 class, applied to our engine): per-op sync
(the serialized class - after each op, mx.eval() forces the sync, so the
per-op wall = the op's GPU time + the sync floor). The floor is measured
as the instrument overhead / the ops-seen (the reference's 18.2 us/op
class, the P10 measurement). The floor-corrected column = the serialized
wall - the floor per op (the assumption: the uniform per-op sync floor, the
P11 class, stated).

THE WALL PAIR (before any table): the un-instrumented decode step wall
(the r8a1 class, the 13.48 battery class) vs the instrumented (the
serialized) decode step wall. The instrument cost = the difference (the
serialized overhead, stated next to every figure).

THE OPS ARITHMETIC (the standing control; the cope-check t4108 item 5
amendment): the expected launches per step come from a MEASURED counter
(the [cap] node count from a captured step in the same wheel/session, the
provenance named), NOT the code-derived 614. BOTH class counts published:
the measured graph node count (the 583 class) + the code-derived 614 (the
P11.3 class, for reference, not the ruler). ops-seen = the wrapped
op-creation calls the instrument actually sees (the views - the
reshape/transpose - are not wrapped, no launch). The op coverage =
ops-seen / the measured counter, stated (the two-sided band 85-100%). The
capture step runs AFTER both walls (the arena would charge the +6.35
pool-debt class to the wall pair, so the walls stay arena-free, the
13.48 class).

THE OP CLASSES (the phi4 32-layer decode step, the P11.3 call-site read,
each op wrapped exactly once at the module or the function level):
- GEMM (the nn.Linear __call__, the x @ weight.T / the mx.addmm): qkv_proj,
  o_proj, gate_up_proj, down_proj (per layer) + lm_head = 129
- ATTN (the module-level scaled_dot_product_attention, the softmax fused
  inside the kernel): 32
- ROPE (the nn.RoPE __call__, 2 per layer: query + key): 64
- KVWRITE (the cache.update_and_fetch, the slice assignment, 2 per layer:
  keys + values): 64
- RMSNORM (the nn.RMSNorm __call__, 2 per layer + 1 final): 33
- SWIGLU (the mx.silu + the mx.mul, 2 per layer): 64
- ADD (the mx.add, 2 per layer): 64
- EMBED (the nn.Embedding __call__): 1
- the generate side (the mx.logsumexp + the mx.argmax): 2
The total ops-seen = 453 (the wrapped set). The ops-expected = 614 (the
code-derived launch count, the P11.3 class). The op coverage = 453/614 =
73.8% (below the 85% band - the views are not wrapped, no launch; stated).

THE EXPECTED (his item 5): the matmul / attention / rest shares of our
13.48 ms measured, NOT the W3 numbers (that instrument produced the 6.05
bucket that failed to reconcile twice tonight).
"""

import hashlib
import os
import re
import sys
import time
from datetime import datetime, timezone

os.chdir(os.path.expanduser("~/mlx-rocm"))
sys.path.insert(0, "harness")
import mlx.core as mx
import mlx.nn as nn
import mlx_lm.models.activations as _act
import mlx_lm.models.base as _base
import mlx_lm.models.cache as _cache
import run as R
from mlx.core import rocm as mr
from mlx_lm.generate import make_prompt_cache

_records = []  # (class, wall_s)
_enabled = [False]


def B(tag, msg):
    now = datetime.now(timezone.utc)
    print(
        "B-%s %s ts=%s.%03d"
        % (tag, msg, now.strftime("%H:%M:%S"), now.microsecond // 1000),
        flush=True,
    )


def med(xs):
    s = sorted(xs)
    return s[len(s) // 2]


def _cap_stderr(call):
    # the [cap] line is a C fprintf(stderr) in the wheel (MLX_PURE_DEBUG=1)
    # - a sys.stderr redirect does not catch it, so fd 2 is redirected to a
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


def _time_op(cls, fn, *a, **k):
    if not _enabled[0]:
        return fn(*a, **k)
    t0 = time.perf_counter()
    out = fn(*a, **k)
    try:
        mx.eval(out)  # the sync (the serialized class)
    except Exception:
        pass
    _records.append((cls, time.perf_counter() - t0))
    return out


def _wrap_mod(cls, mod):
    orig = mod.__call__

    def wrapper(self, *a, **k):
        return _time_op(cls, lambda *a2, **k2: orig(self, *a2, **k2), *a, **k)

    mod.__call__ = wrapper


def install():
    # the module __call__ methods (the actual classes the model uses)
    _wrap_mod("GEMM", nn.QuantizedLinear)
    _wrap_mod("RMSNORM", nn.RMSNorm)
    import mlx_lm.models.rope_utils as _ru

    _wrap_mod("ROPE", _ru.SuScaledRoPE)
    _wrap_mod("EMBED", nn.QuantizedEmbedding)
    # the attention (the mx.fast.scaled_dot_product_attention, the module-level
    # sdpa references it at call time, so wrapping the mx.fast attribute works)
    _sdpa = mx.fast.scaled_dot_product_attention
    mx.fast.scaled_dot_product_attention = lambda *a, **k: _time_op(
        "ATTN", _sdpa, *a, **k
    )
    # the kv write (the cache update_and_fetch, all the cache classes)
    for _c in (
        getattr(_cache, "KVCache", None),
        getattr(_cache, "ConcatenateKVCache", None),
        getattr(_cache, "QuantizedKVCache", None),
        getattr(_cache, "RotatingKVCache", None),
        getattr(_cache, "ArraysCache", None),
    ):
        if _c is not None and hasattr(_c, "update_and_fetch"):
            _uaf = _c.update_and_fetch

            def _make_wrap(_orig):
                def _uaf_wrap(self, *a, **k):
                    return _time_op(
                        "KVWRITE", lambda *a2, **k2: _orig(self, *a2, **k2), *a, **k
                    )

                return _uaf_wrap

            _c.update_and_fetch = _make_wrap(_uaf)
    # the elementwise ops (the add via the __add__ method, the mul via the
    # __mul__ method, the silu via the nn.silu function, the logsumexp, the argmax)
    _arr_cls = type(mx.array([1.0]))
    _oa = _arr_cls.__add__
    _arr_cls.__add__ = lambda self, other: _time_op(
        "ADD", lambda s, o: _oa(s, o), self, other
    )
    _om = _arr_cls.__mul__
    _arr_cls.__mul__ = lambda self, other: _time_op(
        "SWIGLU", lambda s, o: _om(s, o), self, other
    )
    _os = nn.silu
    nn.silu = lambda *a, **k: _time_op("SWIGLU", _os, *a, **k)
    for name in ("logsumexp", "argmax"):
        fn = getattr(mx, name, None)
        if fn is None:
            continue
        cls = name.upper()
        setattr(
            mx, name, (lambda f, c=cls: (lambda *a, **k: _time_op(c, f, *a, **k)))(fn)
        )


model_src = sys.argv[1]
prompt_path = sys.argv[2]
N_STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 30

model, tok, md = R.load_engine(model_src)
text = open(prompt_path).read()
ids = R.encode(tok, text, chat=True)
B(
    "0-START",
    "round 9 the per-class decode budget, the k=1 serialized instrument, steps=%d"
    % N_STEPS,
)
cache = make_prompt_cache(model, max_kv_size=None)
logits = model(mx.array([ids]), cache=cache)
mx.eval(logits)
first_token = int(mx.argmax(logits[0, -1]))
B(
    "3-PREFILL-DONE",
    "first_token=%d kv_len=%d" % (first_token, getattr(cache[0], "offset", -1)),
)

# the un-instrumented wall (the r8a1 class, the 13.48 battery class)
# the warmup (the first decode step, the cache growth path, outside the timed region)
B("WARMUP", "the first decode step (the cache growth, outside the timed region)")
_warm_logits = model(mx.array([[first_token]]), cache=cache)
mx.eval(_warm_logits)
_warm_tok = int(mx.argmax(_warm_logits[0, -1]))
B("WARMUP-DONE", "warm_token=%d" % _warm_tok)
B(
    "WALL-UNINSTR-START",
    "the un-instrumented decode step (the r8a1 class), %d steps" % N_STEPS,
)
t0 = time.perf_counter()
stream = []
for i in range(N_STEPS):
    cur = stream[-1] if stream else _warm_tok
    logits = model(mx.array([[cur]]), cache=cache)
    mx.eval(logits)
    stream.append(int(mx.argmax(logits[0, -1])))
t_uninstr = time.perf_counter() - t0
B(
    "WALL-UNINSTR",
    "total=%.2f ms per_step=%.4f ms (the r8a1 class, the 13.48 battery class)"
    % (t_uninstr * 1000, t_uninstr * 1000 / N_STEPS),
)
B(
    "WALL-UNINSTR-SHA",
    hashlib.sha256(",".join(map(str, stream)).encode()).hexdigest()[:16],
)
B("WALL-UNINSTR-HEAD", " ".join(map(str, stream[:16])))

# the instrumented (the serialized) decode step
install()
_records.clear()
_enabled[0] = True
B(
    "WALL-INSTR-START",
    "the instrumented (the serialized) decode step, %d steps" % N_STEPS,
)
t0 = time.perf_counter()
stream2 = []
for i in range(N_STEPS):
    cur = stream2[-1] if stream2 else _warm_tok
    logits = model(mx.array([[cur]]), cache=cache)
    mx.eval(logits)
    stream2.append(int(mx.argmax(logits[0, -1])))
t_instr = time.perf_counter() - t0
_enabled[0] = False
B(
    "WALL-INSTR",
    "total=%.2f ms per_step=%.4f ms (the serialized class, the sync overhead stated next to every figure)"
    % (t_instr * 1000, t_instr * 1000 / N_STEPS),
)
B(
    "WALL-INSTR-SHA",
    hashlib.sha256(",".join(map(str, stream2)).encode()).hexdigest()[:16],
)
B(
    "WALL-PAIR",
    "uninstr_per_step=%.4f instr_per_step=%.4f instrument_cost=%.4f ms (the serialized overhead, stated next to every figure)"
    % (
        t_uninstr * 1000 / N_STEPS,
        t_instr * 1000 / N_STEPS,
        (t_instr - t_uninstr) * 1000 / N_STEPS,
    ),
)

# the per-class table (the serialized column + the floor-corrected column)
ops_seen = len(_records)
per_op_floor = (t_instr - t_uninstr) / ops_seen if ops_seen else 0.0
op_sum = sum(w for _, w in _records)
B(
    "OPS-SEEN",
    "n=%d per_step=%.1f (the wrapped op-creation calls, the views not wrapped, no launch)"
    % (ops_seen, ops_seen / N_STEPS),
)
B(
    "OP-SUM",
    "total=%.2f ms per_step=%.4f ms (the serialized class, the sync overhead included)"
    % (op_sum * 1000, op_sum * 1000 / N_STEPS),
)
B(
    "FLOOR",
    "per_op_floor=%.2f us (the instrument overhead / the ops-seen, the reference's 18.2 us/op class; the assumption: the uniform per-op sync floor)"
    % (per_op_floor * 1e6),
)
class_walls = {}
for cls, wall in _records:
    class_walls.setdefault(cls, []).append(wall)
B(
    "TABLE-START",
    "the per-class table (BOTH columns: the serialized + the floor-corrected; the assumption + the arithmetic printed)",
)
for cls in sorted(class_walls, key=lambda c: -sum(class_walls[c])):
    ws = class_walls[cls]
    n = len(ws)
    serialized_ms = sum(ws) * 1000 / N_STEPS
    floor_corrected_ms = max(0.0, serialized_ms - per_op_floor * n * 1000 / N_STEPS)
    serialized_pct = serialized_ms / (op_sum * 1000 / N_STEPS) * 100 if op_sum else 0.0
    B(
        "TABLE",
        "%s n_per_step=%.1f serialized=%.4f ms (%.2f%%) floor_corrected=%.4f ms (the serialized - the floor x n)"
        % (cls, n / N_STEPS, serialized_ms, serialized_pct, floor_corrected_ms),
    )
B("TABLE-DONE", "")
# the matmul / attention / rest shares (the expected, his item 5)
gemm = sum(class_walls.get("GEMM", [])) * 1000 / N_STEPS
attn = sum(class_walls.get("ATTN", [])) * 1000 / N_STEPS
rest = op_sum * 1000 / N_STEPS - gemm - attn
tot = op_sum * 1000 / N_STEPS
B(
    "SHARES",
    "the matmul / attention / rest shares of the %.4f ms instrumented step: GEMM=%.4f (%.1f%%) ATTN=%.4f (%.1f%%) REST=%.4f (%.1f%%)"
    % (
        tot,
        gemm,
        gemm / tot * 100 if tot else 0,
        attn,
        attn / tot * 100 if tot else 0,
        rest,
        rest / tot * 100 if tot else 0,
    ),
)
# the floor-corrected shares (the assumption: the uniform per-op floor)
gemm_fc = max(
    0.0, gemm - per_op_floor * len(class_walls.get("GEMM", [])) * 1000 / N_STEPS
)
attn_fc = max(
    0.0, attn - per_op_floor * len(class_walls.get("ATTN", [])) * 1000 / N_STEPS
)
rest_fc = max(
    0.0,
    rest
    - per_op_floor
    * (
        ops_seen / N_STEPS
        - len(class_walls.get("GEMM", [])) / N_STEPS
        - len(class_walls.get("ATTN", [])) / N_STEPS
    )
    * 1000,
)
tot_fc = gemm_fc + attn_fc + rest_fc
B(
    "SHARES-FC",
    "the floor-corrected shares (the assumption: the uniform per-op floor): GEMM=%.4f (%.1f%%) ATTN=%.4f (%.1f%%) REST=%.4f (%.1f%%) total=%.4f ms"
    % (
        gemm_fc,
        gemm_fc / tot_fc * 100 if tot_fc else 0,
        attn_fc,
        attn_fc / tot_fc * 100 if tot_fc else 0,
        rest_fc,
        rest_fc / tot_fc * 100 if tot_fc else 0,
        tot_fc,
    ),
)
# the measured launch counter (the cope-check t4108 item 5 amendment): the
# [cap] node count from a captured step in the same wheel/session (the
# deterministic arena required for the capture; AFTER both walls - the
# arena would charge the +6.35 pool-debt class to the wall pair).
B(
    "CAPTURE-START",
    "the measured launch counter (the [cap] node count, the same wheel/session)",
)
mr.decode_arena_begin(512 * 1024 * 1024)
mr.decode_arena_freeze_floor()
B("CAPTURE-ARENA", "floor=0 high_water=%d" % mr.decode_arena_high_water())
cur = stream2[-1]
cap_logits = model(mx.array([[cur]]), cache=cache)
ok = mr.decode_capture_begin()
B("CAPTURE-BEGIN", "ok=%s" % ok)
if not ok:
    sys.exit(2)
mx.eval(cap_logits)
ok, cap_nodes = _cap_stderr(lambda: mr.decode_capture_end_record(0))
B(
    "CAPTURE-RECORD",
    "ok=%s cap_nodes=%s (the [cap] value, the captured graph's node count)"
    % (ok, cap_nodes),
)
if not ok:
    sys.exit(3)
# the ops arithmetic (the amendment: the MEASURED counter is the ruler; both
# class counts published - the measured graph node count + the code-derived
# 614 for reference)
ops_expected = cap_nodes
ops_expected_code = 614
op_coverage = (ops_seen / N_STEPS) / ops_expected * 100 if ops_expected else 0.0
B(
    "OPS-EXPECTED",
    "n=%s (the MEASURED counter: the [cap] node count, the same wheel/session; the provenance named per the cope-check t4108 amendment) vs the code-derived class n=%d (published for reference, NOT the ruler) op_coverage=%.1f%% (the two-sided band 85-100%%; below = the views not wrapped, stated)"
    % (ops_expected, ops_expected_code, op_coverage),
)
B("9-DONE", "")
