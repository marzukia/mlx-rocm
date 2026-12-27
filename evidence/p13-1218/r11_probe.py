#!/usr/bin/env python3
"""P13.2b round 11 (the cloudy ROUND 10 ruling, the in-band coverage run,
~2 min, one arm, one process, one wheel): extend the wraps to the KV class
(192: the __setitem__ 128 + the __getitem__ 64), the SWIGLU compiled chain
(32: the phi3.swiglu compiled function - the r9 nn.silu/__mul__ wrap never
fired because the model's swiglu is @partial(mx.compile) - it is called as
phi3.swiglu, not via nn.silu/__mul__), and the small class (the lm_head f32
matmul + cast, the embedding dequantize) -> 583/583 = 100% op coverage.

THE WRAP SET (leaf-level, one wrap = one launch, the r10 audit mapping):
- GEMM: QuantizedLinear.__call__ (128 = QuantizedMatmul 128)
- LMHEAD_M: mx.matmul (1 = Matmul 1, the f32_logits wrapper's lm_head matmul)
- LMHEAD_C: the array .astype (1 = AsType 1, the f32_logits cast)
- ATTN: mx.fast.scaled_dot_product_attention (32 = SDPA 32)
- ROPE: SuScaledRoPE.__call__ (64 = RoPE 64; the rope_freqs_patch's
  freq_call is the installed __call__ - wrapping the installed attribute)
- RMSNORM: RMSNorm.__call__ (65 = RMSNorm 65)
- ADD: the array __add__ (64 = Add 64, the residual adds)
- SWIGLU: mlx_lm.models.phi3.swiglu (32 = the compiled chain 32, 1/layer)
- KVSET: the array __setitem__ (128 = SliceUpdate 64 + SliceUpdate Prod 64,
  the QuantizedKV... KVCache writes: the keys/values writes, 2/layer)
- KVGET: the array __getitem__ (67 = Slice 64 + Gather 3; the 64 = the KV
  reads (keys_and_values, 2/layer), the 3 = the embedding's
  weight/scales/biases lookups)
- DEQUANT: mx.dequantize (1 = Quantize 1, the embedding's dequantize)
Total = 583 = the [cap] measured launch counter (the same run).

The token derivation uses mx.squeeze (a view, no launch) + mx.argmax so the
probe's own loop adds no array __getitem__ to the instrumented count
(r10 lesson: the count must close at 583/583, not 584/583).

GATES (the cloudy pre-registration): op coverage 583/583 AND the corrected
partition inside 85-100% of the un-instrumented wall, else SHAPE-ONLY, no
budget. BOTH columns (serialized + floor-corrected), the floor re-derived
over the 583 wrapped calls with the arithmetic on the line; the wall pair
printed FIRST; the stream sha; NO speed sentence (the standing instrument
rule). THE LABEL-TO-CLASS MAPPING is printed from the same run (the dot
histogram + the per-class counts, the totals reconciled - the r10
"asserted, not shown" fix).

THE SHARES (the r10 correction): both share columns recomputed from the
printed rows; the serialized denominator = the per-step op_sum (named);
the floor-corrected denominator = the fc row-sum total (named) - the r9a1
unit bug (the rest line's extra /N_STEPS) is fixed here.
"""

import hashlib
import os
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone

os.chdir(os.path.expanduser("~/mlx-rocm"))
sys.path.insert(0, "harness")
import mlx.core as mx
import mlx.nn as nn
import mlx_lm.models.phi3 as _phi3
import mlx_lm.models.rope_utils as _ru
import run as R
from mlx.core import rocm as mr
from mlx_lm.generate import make_prompt_cache

N_STEPS = 30
DOT_STEPS = 5
DOTFILE = "/tmp/p132b/r11a1/step%d.dot"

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
    # the module __call__ methods (leaf-level, one wrap = one launch)
    _wrap_mod("GEMM", nn.QuantizedLinear)
    _wrap_mod("RMSNORM", nn.RMSNorm)
    _wrap_mod(
        "ROPE", _ru.SuScaledRoPE
    )  # the installed __call__ (the freq_call, the rope_freqs_patch)
    # the attention (the module-level sdpa, the 1:1 launch)
    _sdpa = mx.fast.scaled_dot_product_attention
    mx.fast.scaled_dot_product_attention = lambda *a, **k: _time_op(
        "ATTN", _sdpa, *a, **k
    )
    # the swiglu compiled chain (the phi3.swiglu compiled function, 1/layer)
    _sw = _phi3.swiglu
    _phi3.swiglu = lambda gate, x: _time_op("SWIGLU", _sw, gate, x)
    # the lm_head f32 path (the f32_logits wrapper's mx.matmul + the cast)
    _mm = mx.matmul
    mx.matmul = lambda *a, **k: _time_op("LMHEAD_M", _mm, *a, **k)
    _arr_cls = type(mx.array([1.0]))
    _ast = _arr_cls.astype
    _arr_cls.astype = lambda self, *a, **k: _time_op(
        "LMHEAD_C", lambda s, *a2, **k2: _ast(s, *a2, **k2), self, *a, **k
    )
    # the kv class (the 192 launch ops: the writes 128 + the reads 64 + the
    # embedding lookups 3 in the __getitem__ count)
    _os = _arr_cls.__setitem__
    _arr_cls.__setitem__ = lambda self, key, value: _time_op(
        "KVSET", lambda s, k, v: _os(s, k, v), self, key, value
    )
    _og = _arr_cls.__getitem__
    _arr_cls.__getitem__ = lambda self, key: _time_op(
        "KVGET", lambda s, k: _og(s, k), self, key
    )
    # the residual adds (the ADD 64, the r9a1 class - the leaf-level set must
    # carry it, the r11a1 omission named)
    _oa = _arr_cls.__add__
    _arr_cls.__add__ = lambda self, other: _time_op(
        "ADD", lambda s, o: _oa(s, o), self, other
    )
    # the embedding's dequantize (the Quantize 1 label)
    _dq = mx.dequantize
    mx.dequantize = lambda *a, **k: _time_op("DEQUANT", _dq, *a, **k)


model_src = sys.argv[1]
prompt_path = sys.argv[2]

model, tok, md = R.load_engine(model_src)
text = open(prompt_path).read()
ids = R.encode(tok, text, chat=True)
B(
    "0-START",
    "round 11 the in-band coverage run (the leaf-level wrap set, the 583/583 target), steps=%d"
    % N_STEPS,
)
cache = make_prompt_cache(model, max_kv_size=None)
logits = model(mx.array([ids]), cache=cache)
mx.eval(logits)
first_token = int(
    mx.argmax(logits[0, -1])
)  # the prefill logits are (1, 978, V) - all prompt tokens; the [0, -1] form (the r9a1 class; the squeeze form is the decode-step shape only)
B(
    "3-PREFILL-DONE",
    "first_token=%d kv_len=%d" % (first_token, getattr(cache[0], "offset", -1)),
)

# the dot-export segment (the measured per-label histogram, the same run,
# un-timed, the arena-free real steps; the r10 audit class, 5 steps)
B(
    "DOT-SEGMENT-START",
    "the measured dot histogram, %d steps (the label-to-class mapping source, the same wheel/session)"
    % DOT_STEPS,
)
dot_hists = []
stream0 = []
for i in range(DOT_STEPS):
    cur = stream0[-1] if stream0 else first_token
    logits = model(mx.array([[cur]]), cache=cache)
    mx.export_to_dot(DOTFILE % i, logits)
    with open(DOTFILE % i) as f:
        content = f.read()
    labels = re.findall(r"label =\"([^\"]*)\"", content)
    dot_hists.append(Counter(labels))
    mx.eval(logits)
    stream0.append(int(mx.argmax(mx.squeeze(logits))))
B(
    "DOT-TOTAL",
    "total_ops_per_step min=%d max=%d (the r6a 973 class, the measured dot counter)"
    % (
        min(sum(h.values()) for h in dot_hists),
        max(sum(h.values()) for h in dot_hists),
    ),
)
dot_rows = []
all_labels = set()
for h in dot_hists:
    all_labels.update(h.keys())
for lab in all_labels:
    ns = sorted(h.get(lab, 0) for h in dot_hists)
    dot_rows.append((ns[len(ns) // 2], lab))
dot_rows.sort(key=lambda r: (-r[0], r[1]))
for cnt, lab in dot_rows:
    B("DOT-LABEL", "%d %s" % (cnt, lab))
B("DOT-SEGMENT-DONE", "distinct_labels=%d" % len(dot_rows))

# the warmup (the first decode step, outside the timed region)
B("WARMUP", "the first decode step (the cache growth, outside the timed region)")
_warm_logits = model(mx.array([[first_token]]), cache=cache)
mx.eval(_warm_logits)
_warm_tok = int(mx.argmax(mx.squeeze(_warm_logits)))
B("WARMUP-DONE", "warm_token=%d" % _warm_tok)

# the wall pair (printed FIRST, per the gate): the un-instrumented wall, then
# the instrumented (the serialized) wall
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
    stream.append(int(mx.argmax(mx.squeeze(logits))))
t_uninstr = time.perf_counter() - t0
B(
    "WALL-UNINSTR",
    "total=%.2f ms per_step=%.4f ms (the 13.48 battery class)"
    % (t_uninstr * 1000, t_uninstr * 1000 / N_STEPS),
)
B(
    "WALL-UNINSTR-SHA",
    hashlib.sha256(",".join(map(str, stream)).encode()).hexdigest()[:16],
)
B("WALL-UNINSTR-HEAD", " ".join(map(str, stream[:16])))

install()
_records.clear()
_enabled[0] = True
B(
    "WALL-INSTR-START",
    "the instrumented (the serialized, the leaf-level wrap set) decode step, %d steps"
    % N_STEPS,
)
t0 = time.perf_counter()
stream2 = []
for i in range(N_STEPS):
    cur = stream2[-1] if stream2 else _warm_tok
    logits = model(mx.array([[cur]]), cache=cache)
    mx.eval(logits)
    stream2.append(int(mx.argmax(mx.squeeze(logits))))
t_instr = time.perf_counter() - t0
_enabled[0] = False
B(
    "WALL-INSTR",
    "total=%.2f ms per_step=%.4f ms (the serialized class)"
    % (t_instr * 1000, t_instr * 1000 / N_STEPS),
)
B(
    "WALL-INSTR-SHA",
    hashlib.sha256(",".join(map(str, stream2)).encode()).hexdigest()[:16],
)
B("WALL-INSTR-HEAD", " ".join(map(str, stream2[:16])))
B(
    "WALL-PAIR",
    "uninstr_per_step=%.4f instr_per_step=%.4f instrument_cost=%.4f ms (the serialized overhead, stated next to every figure)"
    % (
        t_uninstr * 1000 / N_STEPS,
        t_instr * 1000 / N_STEPS,
        (t_instr - t_uninstr) * 1000 / N_STEPS,
    ),
)

# the measured launch counter (the [cap] node count, the same wheel/session;
# the capture runs AFTER the walls, the arena armed for the capture only)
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
# the [cap] line is a C fprintf(stderr) - a sys.stderr redirect does not
# catch it; fd 2 is redirected to a pipe around the call
saved = os.dup(2)
r, w = os.pipe()
os.dup2(w, 2)
os.close(w)
try:
    ok = mr.decode_capture_end_record(0)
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
_cap_out = b"".join(chunks).decode("utf-8", "replace")
_m = re.search(r"\[cap\] captured (\d+) nodes", _cap_out)
cap_nodes = int(_m.group(1)) if _m else None
B(
    "CAPTURE-RECORD",
    "ok=%s cap_nodes=%s (the [cap] value, the measured launch counter)"
    % (ok, cap_nodes),
)
if not ok:
    sys.exit(3)

# the ops arithmetic (the amendment: the MEASURED counter is the ruler; both
# class counts published; the KVSET 2:1 named - each __setitem__ creates 2
# write launches (the SliceUpdate + the SliceUpdate Prod, the same run's dot))
ops_calls = len(_records)
kvset_calls = sum(1 for c, _ in _records if c == "KVSET")
ops_launch_equiv = ops_calls + kvset_calls  # the 64 extra Prod launches
B(
    "OPS-SEEN",
    "calls=%d per_step=%.1f (the leaf-level wrap set) + the KVSET 2:1 (each __setitem__ creates 2 write launches: the SliceUpdate + the SliceUpdate Prod, the same run's dot) = launch_equiv=%d per_step=%.1f (the r10 audit class)"
    % (ops_calls, ops_calls / N_STEPS, ops_launch_equiv, ops_launch_equiv / N_STEPS),
)
B(
    "OPS-EXPECTED",
    "n=%s (the MEASURED counter: the [cap] node count, the same wheel/session; the provenance named per the cope-check t4108 amendment) vs the code-derived class n=614 (published for reference, NOT the ruler) op_coverage=%.1f%% (the 583/583 target: the launch_equiv vs the [cap] counter)"
    % (cap_nodes, ops_launch_equiv / N_STEPS / cap_nodes * 100 if cap_nodes else 0.0),
)

# the per-class table (BOTH columns; the floor re-derived over the 583
# wrapped calls, the arithmetic on the line; the r9a1 unit bug fixed:
# the per-step count is used directly, no extra /N_STEPS)
per_op_floor = (t_instr - t_uninstr) / ops_calls if ops_calls else 0.0
op_sum = sum(w for _, w in _records)
B(
    "OP-SUM",
    "total=%.2f ms per_step=%.4f ms (the serialized class, the sync overhead included)"
    % (op_sum * 1000, op_sum * 1000 / N_STEPS),
)
B(
    "FLOOR",
    "per_op_floor=%.2f us (the instrument overhead / the ops-calls: (%.4f - %.4f) ms / %.1f calls/step = the arithmetic on the line; the sync is per call, the KVSET call covers its 2 write launches; the assumption: the uniform per-call sync floor)"
    % (
        per_op_floor * 1e6,
        t_instr * 1000 / N_STEPS,
        t_uninstr * 1000 / N_STEPS,
        ops_calls / N_STEPS,
    ),
)
class_walls = defaultdict(list)
for cls, wall in _records:
    class_walls[cls].append(wall)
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
        "%s n_per_step=%.1f serialized=%.4f ms (%.2f%%) floor_corrected=%.4f ms (the serialized - the floor x n; the floor x n = %.4f us x %.1f = the arithmetic)"
        % (
            cls,
            n / N_STEPS,
            serialized_ms,
            serialized_pct,
            floor_corrected_ms,
            per_op_floor * 1e6,
            n / N_STEPS,
        ),
    )
B("TABLE-DONE", "")
# the shares (the r10 correction: recomputed from the printed rows; the
# denominators named on the line)
gemm = (
    sum(class_walls.get("GEMM", [])) * 1000 / N_STEPS
    + sum(class_walls.get("LMHEAD_M", [])) * 1000 / N_STEPS
)
attn = sum(class_walls.get("ATTN", [])) * 1000 / N_STEPS
tot_ser = op_sum * 1000 / N_STEPS
rest_ser = tot_ser - gemm - attn
B(
    "SHARES",
    "the matmul (GEMM + LMHEAD_M) / attention / rest shares of the %.4f ms instrumented op_sum (the denominator = the per-step op_sum, named): GEMM+LMHEAD=%.4f (%.1f%%) ATTN=%.4f (%.1f%%) REST=%.4f (%.1f%%)"
    % (
        tot_ser,
        gemm,
        gemm / tot_ser * 100 if tot_ser else 0,
        attn,
        attn / tot_ser * 100 if tot_ser else 0,
        rest_ser,
        rest_ser / tot_ser * 100 if tot_ser else 0,
    ),
)
# the floor-corrected shares (the denominator = the fc row-sum total, named;
# the r9a1 unit bug fixed - the per-step counts used directly)
gemm_fc = max(
    0.0,
    gemm
    - per_op_floor
    * (len(class_walls.get("GEMM", [])) + len(class_walls.get("LMHEAD_M", [])))
    * 1000
    / N_STEPS,
)
attn_fc = max(
    0.0, attn - per_op_floor * len(class_walls.get("ATTN", [])) * 1000 / N_STEPS
)
n_rest_fc = (
    ops_calls / N_STEPS
    - (
        len(class_walls.get("GEMM", []))
        + len(class_walls.get("LMHEAD_M", []))
        + len(class_walls.get("ATTN", []))
    )
    / N_STEPS
)
rest_fc = max(0.0, rest_ser - per_op_floor * n_rest_fc * 1000)
tot_fc = gemm_fc + attn_fc + rest_fc
B(
    "SHARES-FC",
    "the floor-corrected shares (the denominator = the fc row-sum total %.4f ms, named; the assumption: the uniform per-op floor): GEMM+LMHEAD=%.4f (%.1f%%) ATTN=%.4f (%.1f%%) REST=%.4f (%.1f%%)"
    % (
        tot_fc,
        gemm_fc,
        gemm_fc / tot_fc * 100 if tot_fc else 0,
        attn_fc,
        attn_fc / tot_fc * 100 if tot_fc else 0,
        rest_fc,
        rest_fc / tot_fc * 100 if tot_fc else 0,
    ),
)
B(
    "PARTITION",
    "the corrected partition vs the un-instrumented wall: fc_total=%.4f ms vs wall=%.4f ms = %.1f%% (the gate: inside 85-100%% of the un-instrumented wall, else SHAPE-ONLY, no budget)"
    % (
        tot_fc,
        t_uninstr * 1000 / N_STEPS,
        tot_fc / (t_uninstr * 1000 / N_STEPS) * 100 if t_uninstr else 0,
    ),
)

# the label-to-class mapping (the same run: the dot histogram + the
# per-class counts, the totals reconciled - the r10 "asserted, not shown" fix)
B(
    "MAPPING-START",
    "the label-to-class mapping (the same run: the per-class wrap counts vs the dot label counts; the totals reconciled)",
)
dot_total = sum(c for c, _ in dot_rows)
B(
    "MAPPING",
    "GEMM %.1f = QuantizedMatmul %d (the dot)"
    % (
        len(class_walls.get("GEMM", [])) / N_STEPS,
        (
            [c for c, l in dot_rows if l == "QuantizedMatmul"][0]
            if any(l == "QuantizedMatmul" for _, l in dot_rows)
            else 0
        ),
    ),
)
B(
    "MAPPING",
    "LMHEAD_M %.1f = Matmul %d (the dot)"
    % (
        len(class_walls.get("LMHEAD_M", [])) / N_STEPS,
        (
            [c for c, l in dot_rows if l == "Matmul"][0]
            if any(l == "Matmul" for _, l in dot_rows)
            else 0
        ),
    ),
)
B(
    "MAPPING",
    "LMHEAD_C %.1f = AsType %d (the dot)"
    % (
        len(class_walls.get("LMHEAD_C", [])) / N_STEPS,
        (
            [c for c, l in dot_rows if l == "AsType"][0]
            if any(l == "AsType" for _, l in dot_rows)
            else 0
        ),
    ),
)
B(
    "MAPPING",
    "ATTN %.1f = ScaledDotProductAttention %d (the dot)"
    % (
        len(class_walls.get("ATTN", [])) / N_STEPS,
        (
            [c for c, l in dot_rows if l == "ScaledDotProductAttention"][0]
            if any(l == "ScaledDotProductAttention" for _, l in dot_rows)
            else 0
        ),
    ),
)
B(
    "MAPPING",
    "ROPE %.1f = RoPE %d (the dot)"
    % (
        len(class_walls.get("ROPE", [])) / N_STEPS,
        (
            [c for c, l in dot_rows if l == "RoPE"][0]
            if any(l == "RoPE" for _, l in dot_rows)
            else 0
        ),
    ),
)
B(
    "MAPPING",
    "RMSNORM %.1f = RMSNorm %d (the dot)"
    % (
        len(class_walls.get("RMSNORM", [])) / N_STEPS,
        (
            [c for c, l in dot_rows if l == "RMSNorm"][0]
            if any(l == "RMSNorm" for _, l in dot_rows)
            else 0
        ),
    ),
)
B(
    "MAPPING",
    "ADD %.1f = Add %d (the dot)"
    % (
        len(class_walls.get("ADD", [])) / N_STEPS,
        (
            [c for c, l in dot_rows if l == "Add"][0]
            if any(l == "Add" for _, l in dot_rows)
            else 0
        ),
    ),
)
B(
    "MAPPING",
    "SWIGLU %.1f = CompiledSigmoid... %d (the dot)"
    % (
        len(class_walls.get("SWIGLU", [])) / N_STEPS,
        (
            [c for c, l in dot_rows if l.startswith("CompiledSigmoid")][0]
            if any(l.startswith("CompiledSigmoid") for _, l in dot_rows)
            else 0
        ),
    ),
)
B(
    "MAPPING",
    "KVSET %.1f calls = SliceUpdate %d + SliceUpdate Prod %d (the dot; the 2:1 - each __setitem__ creates 2 write launches)"
    % (
        len(class_walls.get("KVSET", [])) / N_STEPS,
        (
            [c for c, l in dot_rows if l == "SliceUpdate"][0]
            if any(l == "SliceUpdate" for _, l in dot_rows)
            else 0
        ),
        (
            [c for c, l in dot_rows if l == "SliceUpdate Prod"][0]
            if any(l == "SliceUpdate Prod" for _, l in dot_rows)
            else 0
        ),
    ),
)
B(
    "MAPPING",
    "KVGET %.1f = Slice %d + Gather %d (the dot; the 3 Gathers = the embedding's weight/scales/biases lookups)"
    % (
        len(class_walls.get("KVGET", [])) / N_STEPS,
        (
            [c for c, l in dot_rows if l == "Slice"][0]
            if any(l == "Slice" for _, l in dot_rows)
            else 0
        ),
        (
            [c for c, l in dot_rows if l == "Gather"][0]
            if any(l == "Gather" for _, l in dot_rows)
            else 0
        ),
    ),
)
B(
    "MAPPING",
    "DEQUANT %.1f = Quantize %d (the dot)"
    % (
        len(class_walls.get("DEQUANT", [])) / N_STEPS,
        (
            [c for c, l in dot_rows if l == "Quantize"][0]
            if any(l == "Quantize" for _, l in dot_rows)
            else 0
        ),
    ),
)
NO_LAUNCH = {
    "Transpose",
    "Reshape",
    "Split",
    "Broadcast",
    "Squeeze",
    "Flatten",
    "Unflatten",
}
dot_total = sum(c for c, _ in dot_rows)
no_launch_total = sum(c for c, l in dot_rows if l in NO_LAUNCH)
B(
    "MAPPING-DONE",
    "call_total=%.1f/step + the KVSET 2:1 (%.1f extra launches) = launch_equiv=%.1f/step vs dot_launch_class=%d (dot_total=%d - no_launch=%d) vs [cap]=%s (the reconciliation: the 583/583 target)"
    % (
        ops_calls / N_STEPS,
        kvset_calls / N_STEPS,
        ops_launch_equiv / N_STEPS,
        dot_total - no_launch_total,
        dot_total,
        no_launch_total,
        cap_nodes,
    ),
)
B("11-DONE", "")
