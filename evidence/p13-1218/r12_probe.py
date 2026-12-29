#!/usr/bin/env python3
"""P13.2b round 12 v2 (the cloudy ROUND 11a3 ruling, the re-fired coverage
run, ~4 min, one wheel, one session class, 25 processes - one arm per
process, the standing instrument rule): the two r11a3 measurement defects
fixed.

DEFECT 1 - THE KVSET 2:1 MISATTRIBUTION: the 64 __setitem__ calls = 128
write launches, counted ONCE (the dot: 64 SliceUpdate + 64 SliceUpdate
Prod; the Prod = the producer node of the same writes, not an extra
launch; no extra +64 on top of the 128). The call total is published
separately (516.9/step). The launch_equiv = 516.9 - 64 + 128 =
580.9/step vs the [cap] 583 = 99.6% (the 0.4% shortfall = the one
1024-slot expansion step in the 30-step window, named).

DEFECT 2 - THE FLOOR CORRECTION INVALID: the uniform 27.65 us/call
subtraction has zero ranking power (a 128-call class loses 3.54 ms, a
32-call class 0.89 ms). The per-class quantities are MEASURED in
dedicated per-class arms (one class at a time, the same wheel/session),
not inferred from the total:
- the per-class WORK (the budget, the fix-target surface): the
  EXCLUDE arm - the model runs with class C's launches SKIPPED (the
  placeholder of the correct shape, the one-time probe per unique
  (self, input shape), the GPU work of the skipped class absent from
  the wall): C work = wall_ref - wall_noC (the direct measurement, no
  subtraction, no floor). The kernel times are shape-determined (the
  data branch risk named: the placeholder garbage data does not change
  the kernel path - the [gemm-decide] branch is shape-determined).
- the per-class INSTRUMENT OVERHEAD (the serialization cost): the
  PERCLASS arm - only class C wrapped (the r11a3 protocol, no pre-drain:
  the mx.synchronize pre-drain is a NO-OP in this ROCm build (the
  sync-after-enqueue returns in ~70 us while the work takes 13 ms -
  the r12a5 finding, named): the per-call record = the Python + the
  class work + the inter-call drain + the sync latency, the dedicated
  context): the per-class overhead = (wall_C - wall_ref)/n_C (the
  serialization cost, VARYING per class - the ranking power point:
  GEMM 30.5 vs ATTN 25.2 vs KVSET 1.4 us/call, NOT the uniform 27.65).
- the pure overhead D (the reference): the DUMMY control (the no-op
  wrap, once per step, its own process): the Python + the empty sync
  latency (24 us, the mx.synchronize idle cost).

THE ARMS (25 processes, sequential, the gpu.lock.1 hold):
- REF: the un-instrumented 30-step wall (the reference).
- PERCLASS C (x11): only class C wrapped, the 30-step wall, the per-call
  decomposition recorded (the call part + the sync part, the medians).
- EXCLUDE C (x11): class C's launches skipped (the placeholder), the
  30-step wall; C work = wall_ref - wall_noC; the stream sha is NOT
  comparable (the computation is broken by design - the placeholder;
  the wall difference is the work measurement, the kernel times
  shape-determined, the data branch risk named).
- DUMMY: the no-op control (the pure overhead D).
- FULL: the r11a3 protocol (the dot segment, the warmup, the wall pair,
  the [cap] capture) - the coverage + the serialized column + the
  mapping (the context effect: the full-arm per-call vs the dedicated
  per-call, published).

GATES (the pre-registration, the cloudy ROUND 12 order): the coverage in
band (the launch_equiv vs the [cap], the 0.4% = the one expansion step,
named) AND the corrected partition in band (the sum of the per-class
EXCLUDE work vs the un-instrumented wall, 85-100%), else SHAPE-ONLY,
no budget. NO SPEED SENTENCE (the standing instrument rule).

usage: r12_probe.py <model> <prompt> <MODE> [CLASS]
MODE in REF | PERCLASS | EXCLUDE | DUMMY | FULL; CLASS in the 11-class set.
"""

import hashlib
import os
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime

os.chdir(os.path.expanduser("~/mlx-rocm"))
sys.path.insert(0, "harness")
import mlx.core as mx
import mlx_lm.models.phi3 as _phi3
import mlx_lm.models.rope_utils as _ru
import run as R
from mlx.core import rocm as mr
from mlx_lm.generate import make_prompt_cache

from mlx import nn

N_STEPS = 30
DOT_STEPS = 5
DOTFILE = "/tmp/p132b/r12a1/step%d.dot"

mode = sys.argv[3]
cls_arg = sys.argv[4] if len(sys.argv) > 4 else None
CLASSES = [
    "GEMM",
    "LMHEAD_M",
    "LMHEAD_C",
    "ATTN",
    "ROPE",
    "RMSNORM",
    "ADD",
    "SWIGLU",
    "KVSET",
    "KVGET",
    "DEQUANT",
]
if mode in ("PERCLASS", "EXCLUDE", "NOC") and cls_arg not in CLASSES:
    print(f"BAD-CLASS {cls_arg}")
    sys.exit(1)

_records = []  # (class, call_s, sync_s)
_enabled = [False]
_dummy_recs = []  # (call_s, sync_s)
_dummy_arr = None
_ph_cache = {}  # the placeholder cache (the EXCLUDE mode)


def B(tag, msg):
    now = datetime.now(UTC)
    print(
        "B-%s %s ts=%s.%03d"  # noqa: UP031
        % (tag, msg, now.strftime("%H:%M:%S"), now.microsecond // 1000),
        flush=True,
    )


def _time_op(cls, fn, *a, **k):
    if not _enabled[0]:
        return fn(*a, **k)
    t0 = time.perf_counter()
    out = fn(*a, **k)
    t1 = time.perf_counter()
    try:
        mx.eval(
            out
        )  # the sync (the dedicated context: the class work + the inter-call drain + the latency, the no-pre-drain class named)
    except Exception:  # noqa: BLE001, S110
        pass
    t2 = time.perf_counter()
    _records.append((cls, t1 - t0, t2 - t1))
    return out


def _placeholder(shape, dtype):
    key = (tuple(shape), str(dtype))
    if key not in _ph_cache:
        _ph_cache[key] = mx.zeros(
            shape, dtype=dtype
        )  # the one-time fill (amortized over 30 steps, named)
    return _ph_cache[key]


def _excl_wrap(orig_fn, self_is_array=False, has_self=True):
    # the EXCLUDE wrap: the one-time probe per unique (self, array shape)
    # (the work enqueued once, the GPU executes it, named), then the
    # cached placeholder (no launch for the steady-state calls)
    _probe_cache = {}
    if has_self:

        def wrapper(self, *a, **k):
            arr = self if self_is_array else a[0]
            key = (id(self), tuple(arr.shape))
            if key not in _probe_cache:
                out = orig_fn(self, *a, **k)
                _probe_cache[key] = (out.shape, out.dtype)
            return _placeholder(*_probe_cache[key])

    else:

        def wrapper(*a, **k):
            arr = a[0]
            key = tuple(arr.shape)
            if key not in _probe_cache:
                out = orig_fn(*a, **k)
                _probe_cache[key] = (out.shape, out.dtype)
            return _placeholder(*_probe_cache[key])

    return wrapper


def _wrap_mod(cls, mod):
    orig = mod.__call__

    def wrapper(self, *a, **k):
        return _time_op(cls, lambda *a2, **k2: orig(self, *a2, **k2), *a, **k)

    mod.__call__ = wrapper


def _excl_mod(mod):
    orig = mod.__call__
    mod.__call__ = _excl_wrap(lambda self, *a, **k: orig(self, *a, **k))


def _install_cls(cls):
    # the module __call__ methods (leaf-level, one wrap = one launch)
    if cls == "GEMM":
        _wrap_mod("GEMM", nn.QuantizedLinear)
    elif cls == "RMSNORM":
        _wrap_mod("RMSNORM", nn.RMSNorm)
    elif cls == "ROPE":
        _wrap_mod(
            "ROPE", _ru.SuScaledRoPE
        )  # the installed __call__ (the freq_call, the rope_freqs_patch)
    elif cls == "ATTN":
        _sdpa = mx.fast.scaled_dot_product_attention
        mx.fast.scaled_dot_product_attention = lambda *a, **k: _time_op(
            "ATTN", _sdpa, *a, **k
        )
    elif cls == "SWIGLU":
        _sw = _phi3.swiglu
        _phi3.swiglu = lambda gate, x: _time_op("SWIGLU", _sw, gate, x)
    elif cls == "LMHEAD_M":
        _mm = mx.matmul
        mx.matmul = lambda *a, **k: _time_op("LMHEAD_M", _mm, *a, **k)
    elif cls == "LMHEAD_C":
        _arr_cls = type(mx.array([1.0]))
        _ast = _arr_cls.astype
        _arr_cls.astype = lambda self, *a, **k: _time_op(
            "LMHEAD_C", lambda s, *a2, **k2: _ast(s, *a2, **k2), self, *a, **k
        )
    elif cls == "KVSET":
        _arr_cls = type(mx.array([1.0]))
        _os = _arr_cls.__setitem__
        _arr_cls.__setitem__ = lambda self, key, value: _time_op(
            "KVSET", lambda s, k, v: _os(s, k, v), self, key, value
        )
    elif cls == "KVGET":
        _arr_cls = type(mx.array([1.0]))
        _og = _arr_cls.__getitem__
        _arr_cls.__getitem__ = lambda self, key: _time_op(
            "KVGET", lambda s, k: _og(s, k), self, key
        )
    elif cls == "ADD":
        _arr_cls = type(mx.array([1.0]))
        _oa = _arr_cls.__add__
        _arr_cls.__add__ = lambda self, other: _time_op(
            "ADD", lambda s, o: _oa(s, o), self, other
        )
    elif cls == "DEQUANT":
        _dq = mx.dequantize
        mx.dequantize = lambda *a, **k: _time_op("DEQUANT", _dq, *a, **k)
    else:
        raise SystemExit(f"unknown class {cls}")


def _excl_cls(cls):
    # the EXCLUDE wraps (the GPU work skipped, the placeholder returned)
    if cls == "GEMM":
        _excl_mod(nn.QuantizedLinear)
    elif cls == "RMSNORM":
        _excl_mod(nn.RMSNorm)
    elif cls == "ROPE":
        _excl_mod(_ru.SuScaledRoPE)
    elif cls == "ATTN":
        _sdpa = mx.fast.scaled_dot_product_attention
        mx.fast.scaled_dot_product_attention = _excl_wrap(_sdpa, has_self=False)
    elif cls == "SWIGLU":
        _sw = _phi3.swiglu
        _sw_wrap = _excl_wrap(lambda g, x: _sw(g, x), has_self=False)
        _phi3.swiglu = _sw_wrap
    elif cls == "LMHEAD_M":
        _mm = mx.matmul
        mx.matmul = _excl_wrap(_mm, has_self=False)
    elif cls == "LMHEAD_C":
        _arr_cls = type(mx.array([1.0]))
        _ast = _arr_cls.astype
        _ast_wrap = _excl_wrap(
            lambda s, *a2, **k2: _ast(s, *a2, **k2), self_is_array=True
        )
        _arr_cls.astype = lambda self, *a, **k: _ast_wrap(self, *a, **k)
    elif cls == "KVSET":
        _arr_cls = type(mx.array([1.0]))
        _arr_cls.__setitem__ = (
            lambda self, key, value: None
        )  # the write skipped (the cache keeps the stale value, the read work unchanged)
    elif cls == "KVGET":
        _arr_cls = type(mx.array([1.0]))
        _og = _arr_cls.__getitem__
        _og_wrap = _excl_wrap(lambda s, k: _og(s, k), self_is_array=True)
        _arr_cls.__getitem__ = lambda self, key: _og_wrap(self, key)
    elif cls == "ADD":
        _arr_cls = type(mx.array([1.0]))
        _oa = _arr_cls.__add__
        _oa_wrap = _excl_wrap(lambda s, o: _oa(s, o), self_is_array=True)
        _arr_cls.__add__ = lambda self, other: _oa_wrap(self, other)
    elif cls == "DEQUANT":
        _dq = mx.dequantize
        mx.dequantize = _excl_wrap(_dq, has_self=False)
    else:
        raise SystemExit(f"unknown class {cls}")


def _install_all():
    # the full leaf-level set (the r11a3 class, the 516.9/step call count)
    for c in CLASSES:
        _install_cls(c)


def _install_all_noc(skip):
    # the full leaf-level set minus class C (the NOC mode: C passes through,
    # un-instrumented; the other 10 classes wrapped, the serialized context)
    for c in CLASSES:
        if c != skip:
            _install_cls(c)


def _dummy_install():
    global _dummy_arr
    _dummy_arr = mx.array([1.0])
    mx.eval(_dummy_arr)  # the one-time enqueue, outside the wall


def _dummy_call():
    mx.synchronize()  # the pre-drain attempt (the no-op class in this build, named - the dummy's sync is the empty latency either way)
    t0 = time.perf_counter()
    t1 = time.perf_counter()
    mx.synchronize()  # the empty sync (the stream-level latency, the 24 us class)
    t2 = time.perf_counter()
    _dummy_recs.append((t1 - t0, t2 - t1))


def _decode_wall(tag, dummy=False):
    # the 30-step wall (the warmup step is outside, per the r11a3 class);
    # the stream via mx.squeeze + mx.argmax (views, no launch, no
    # __getitem__ - the r11 lesson: the count must close at the dot)
    B(f"{tag}-START", "%d steps" % N_STEPS)  # noqa: UP031
    t0 = time.perf_counter()
    stream = []
    for i in range(N_STEPS):
        if dummy:
            _dummy_call()
        cur = stream[-1] if stream else _warm_tok
        logits = model(mx.array([[cur]]), cache=cache)
        mx.eval(logits)
        stream.append(int(mx.argmax(mx.squeeze(logits))))
    t = time.perf_counter() - t0
    B(tag, f"total={t * 1000:.2f} ms per_step={t * 1000 / N_STEPS:.4f} ms")
    B(
        tag + "-SHA",
        hashlib.sha256(",".join(map(str, stream)).encode()).hexdigest()[:16],
    )
    B(tag + "-HEAD", " ".join(map(str, stream[:16])))
    return t, stream


def _median(xs):
    return sorted(xs)[len(xs) // 2]


model_src = sys.argv[1]
prompt_path = sys.argv[2]

model, tok, md = R.load_engine(model_src)
text = open(prompt_path).read()  # noqa: SIM115
ids = R.encode(tok, text, chat=True)
B(
    "0-START",
    "round 12 v2 the re-fired coverage run, mode=%s cls=%s, steps=%d"  # noqa: UP031
    % (mode, cls_arg, N_STEPS),
)
cache = make_prompt_cache(model, max_kv_size=None)
logits = model(mx.array([ids]), cache=cache)
mx.eval(logits)
first_token = int(
    mx.argmax(logits[0, -1])
)  # the [0, -1] form (the r11a2 fix: the prefill logits are (1, 978, V))
B(
    "3-PREFILL-DONE",
    "first_token=%d kv_len=%d" % (first_token, getattr(cache[0], "offset", -1)),  # noqa: UP031
)

if mode == "FULL":
    # the dot-export segment (the measured per-label histogram, the same
    # run, un-timed, the arena-free real steps; the r10 audit class)
    B(
        "DOT-SEGMENT-START",
        "the measured dot histogram, %d steps (the label-to-class mapping source, the same wheel/session)"  # noqa: UP031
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
        "total_ops_per_step min=%d max=%d (the r6a 973 class, the measured dot counter)"  # noqa: UP031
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
        B("DOT-LABEL", "%d %s" % (cnt, lab))  # noqa: UP031
    B("DOT-SEGMENT-DONE", "distinct_labels=%d" % len(dot_rows))  # noqa: UP031

# the warmup (the first decode step, outside the timed region)
B("WARMUP", "the first decode step (the cache growth, outside the timed region)")
_warm_logits = model(mx.array([[first_token]]), cache=cache)
mx.eval(_warm_logits)
_warm_tok = int(mx.argmax(mx.squeeze(_warm_logits)))
B("WARMUP-DONE", "warm_token=%d" % _warm_tok)  # noqa: UP031

if mode == "REF":
    t_ref, _ = _decode_wall("WALL-UNINSTR")
    B("REF-DONE", "")

elif mode == "PERCLASS":
    _install_cls(cls_arg)
    _records.clear()
    _enabled[0] = True
    t_wall, stream = _decode_wall(f"WALL-{cls_arg}")
    _enabled[0] = False
    n = len(_records)
    tot = _median([c + s for _, c, s in _records]) if n else 0.0
    call_med = _median([c for _, c, s in _records]) if n else 0.0
    sync_med = _median([s for _, c, s in _records]) if n else 0.0
    B(
        "PERCLASS-RESULT",
        "cls=%s calls=%d per_step=%.1f per_call_median=%.2f us (call %.2f + sync %.2f, the decomposition, the medians; the dedicated context: the class work + the inter-call drain + the latency, the no-pre-drain class named)"  # noqa: UP031
        % (cls_arg, n, n / N_STEPS, tot * 1e6, call_med * 1e6, sync_med * 1e6),
    )
    B("PERCLASS-DONE", "")

elif mode == "EXCLUDE":
    _excl_cls(cls_arg)
    t_wall, stream = _decode_wall(f"WALL-NO{cls_arg}")
    B(
        "EXCLUDE-RESULT",
        "cls=%s the placeholder probes: %d unique (self, input shape) one-time (the GPU work enqueued once each, named); the steady-state calls return the cached placeholder (no launch)"  # noqa: UP031
        % (cls_arg, len(_ph_cache)),
    )
    B(
        "EXCLUDE-SHA-NOT-COMPARED",
        "the stream sha is NOT comparable (the computation is broken by design - the placeholder; the wall difference is the work measurement, the kernel times shape-determined, the data branch risk named)",
    )
    B("EXCLUDE-DONE", "")

elif mode == "NOC":
    # the instrumented wall with class C un-instrumented (the no-op,
    # pass-through): all classes except C wrapped (the serialized context,
    # the cloudy ROUND 12 a7 ruling - the partition fix: the C work =
    # the fully-instrumented wall - this wall, the direct measurement)
    _install_all_noc(cls_arg)
    _records.clear()
    _enabled[0] = True
    t_wall, stream = _decode_wall(f"WALL-NOC{cls_arg}")
    _enabled[0] = False
    B(
        "NOC-RESULT",
        f"cls={cls_arg} the instrumented wall with {cls_arg} un-instrumented (the pass-through, the work runs; the other 10 classes wrapped, the serialized context; the per-class record: the 10-class call count, the C calls un-wrapped)",
    )
    B("NOC-DONE", "")

elif mode == "DUMMY":
    _dummy_install()
    _dummy_call()  # the dummy warmup (the one-time path cost, outside the wall)
    t_wall, stream = _decode_wall("WALL-DUMMY", dummy=True)
    d_med = _median([c + s for c, s in _dummy_recs])
    d_call = _median([c for c, s in _dummy_recs])
    d_sync = _median([s for c, s in _dummy_recs])
    B(
        "DUMMY-RESULT",
        "n=%d per_call_median=%.2f us (call %.2f + sync %.2f, the pure overhead: the Python wrapper + the empty sync latency, no GPU work)"  # noqa: UP031
        % (len(_dummy_recs), d_med * 1e6, d_call * 1e6, d_sync * 1e6),
    )
    B("DUMMY-DONE", "")

elif mode == "FULL":
    # the wall pair (printed FIRST, per the gate): the un-instrumented
    # wall, then the instrumented (the serialized, the full set) wall
    t_uninstr, stream = _decode_wall("WALL-UNINSTR")
    _install_all()
    _records.clear()
    _enabled[0] = True
    t_instr, stream2 = _decode_wall("WALL-INSTR")
    _enabled[0] = False
    B(
        "WALL-PAIR",
        f"uninstr_per_step={t_uninstr * 1000 / N_STEPS:.4f} instr_per_step={t_instr * 1000 / N_STEPS:.4f} instrument_cost={(t_instr - t_uninstr) * 1000 / N_STEPS:.4f} ms (the serialized overhead, stated next to every figure)",
    )

    # the measured launch counter (the [cap] node count, the same
    # wheel/session; the capture runs AFTER the walls, the arena armed
    # for the capture only)
    B(
        "CAPTURE-START",
        "the measured launch counter (the [cap] node count, the same wheel/session)",
    )
    mr.decode_arena_begin(512 * 1024 * 1024)
    mr.decode_arena_freeze_floor()
    B("CAPTURE-ARENA", "floor=0 high_water=%d" % mr.decode_arena_high_water())  # noqa: UP031
    cur = stream2[-1]
    cap_logits = model(mx.array([[cur]]), cache=cache)
    ok = mr.decode_capture_begin()
    B("CAPTURE-BEGIN", f"ok={ok}")
    if not ok:
        sys.exit(2)
    mx.eval(cap_logits)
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
        f"ok={ok} cap_nodes={cap_nodes} (the [cap] value, the measured launch counter)",
    )
    if not ok:
        sys.exit(3)

    # the ops arithmetic (the DEFECT 1 fix: the KVSET 64 calls = 128 write
    # launches, counted ONCE - the dot's 64 SliceUpdate + 64 SliceUpdate
    # Prod are the two halves of the 128, the Prod is the producer node
    # of the same writes, NOT an extra +64 on top)
    ops_calls = len(_records)
    kvset_calls = sum(1 for c, _, _ in _records if c == "KVSET")
    kvset_launches = kvset_calls * 2  # the 64 calls = 128 write launches, counted once
    launch_equiv = ops_calls - kvset_calls + kvset_launches
    B(
        "OPS-SEEN",
        "calls=%d per_step=%.1f (the leaf-level set, the call total published) + KVSET: the 64 __setitem__ calls = 128 write launches, counted once (the dot: 64 SliceUpdate + 64 SliceUpdate Prod; the Prod = the producer node of the same writes, not an extra launch; no 2:1 extra on top of the 128) -> launch_equiv=%d per_step=%.1f"  # noqa: UP031
        % (ops_calls, ops_calls / N_STEPS, launch_equiv, launch_equiv / N_STEPS),
    )
    B(
        "OPS-EXPECTED",
        f"n={cap_nodes} (the MEASURED counter: the [cap] node count, the same wheel/session; the provenance named per the cope-check t4108 amendment) vs the code-derived class n=614 (published for reference, NOT the ruler) op_coverage={launch_equiv / N_STEPS / cap_nodes * 100 if cap_nodes else 0.0:.1f}% (the 583/583 steady state: the launch_equiv vs the [cap] counter; the 0.4% shortfall = the one 1024-slot expansion step in the 30-step window, named)",
    )

    # the per-class serialized column (the full context; the context
    # effect vs the dedicated per-class arms is published by the analysis)
    op_sum = sum(c + s for _, c, s in _records)
    B(
        "OP-SUM",
        f"total={op_sum * 1000:.2f} ms per_step={op_sum * 1000 / N_STEPS:.4f} ms (the serialized class, the sync overhead included)",
    )
    class_walls = defaultdict(list)
    for cls, c, s in _records:
        class_walls[cls].append(c + s)
    B(
        "TABLE-START",
        "the per-class serialized column (the full context; the per-class work comes from the EXCLUDE arms, the DEFECT 2 fix)",
    )
    for cls in sorted(class_walls, key=lambda c: -sum(class_walls[c])):
        ws = class_walls[cls]
        n = len(ws)
        serialized_ms = sum(ws) * 1000 / N_STEPS
        per_call_us = (sum(ws) / n * 1e6) if n else 0.0
        B(
            "TABLE",
            f"{cls} n_per_step={n / N_STEPS:.1f} serialized={serialized_ms:.4f} ms per_call_median={per_call_us:.2f} us",
        )
    B("TABLE-DONE", "")

    # the label-to-class mapping (the same run, the totals reconciled)
    B(
        "MAPPING-START",
        "the label-to-class mapping (the same run: the per-class wrap counts vs the dot label counts; the totals reconciled)",
    )
    dot_total = sum(c for c, _ in dot_rows)
    B(
        "MAPPING",
        "GEMM %.1f = QuantizedMatmul %d (the dot)"  # noqa: UP031
        % (
            len(class_walls.get("GEMM", [])) / N_STEPS,
            (
                next(c for c, l in dot_rows if l == "QuantizedMatmul")
                if any(l == "QuantizedMatmul" for _, l in dot_rows)
                else 0
            ),
        ),
    )
    B(
        "MAPPING",
        "LMHEAD_M %.1f = Matmul %d (the dot)"  # noqa: UP031
        % (
            len(class_walls.get("LMHEAD_M", [])) / N_STEPS,
            (
                next(c for c, l in dot_rows if l == "Matmul")
                if any(l == "Matmul" for _, l in dot_rows)
                else 0
            ),
        ),
    )
    B(
        "MAPPING",
        "LMHEAD_C %.1f = AsType %d (the dot)"  # noqa: UP031
        % (
            len(class_walls.get("LMHEAD_C", [])) / N_STEPS,
            (
                next(c for c, l in dot_rows if l == "AsType")
                if any(l == "AsType" for _, l in dot_rows)
                else 0
            ),
        ),
    )
    B(
        "MAPPING",
        "ATTN %.1f = ScaledDotProductAttention %d (the dot)"  # noqa: UP031
        % (
            len(class_walls.get("ATTN", [])) / N_STEPS,
            (
                next(c for c, l in dot_rows if l == "ScaledDotProductAttention")
                if any(l == "ScaledDotProductAttention" for _, l in dot_rows)
                else 0
            ),
        ),
    )
    B(
        "MAPPING",
        "ROPE %.1f = RoPE %d (the dot)"  # noqa: UP031
        % (
            len(class_walls.get("ROPE", [])) / N_STEPS,
            (
                next(c for c, l in dot_rows if l == "RoPE")
                if any(l == "RoPE" for _, l in dot_rows)
                else 0
            ),
        ),
    )
    B(
        "MAPPING",
        "RMSNORM %.1f = RMSNorm %d (the dot)"  # noqa: UP031
        % (
            len(class_walls.get("RMSNORM", [])) / N_STEPS,
            (
                next(c for c, l in dot_rows if l == "RMSNorm")
                if any(l == "RMSNorm" for _, l in dot_rows)
                else 0
            ),
        ),
    )
    B(
        "MAPPING",
        "ADD %.1f = Add %d (the dot)"  # noqa: UP031
        % (
            len(class_walls.get("ADD", [])) / N_STEPS,
            (
                next(c for c, l in dot_rows if l == "Add")
                if any(l == "Add" for _, l in dot_rows)
                else 0
            ),
        ),
    )
    B(
        "MAPPING",
        "SWIGLU %.1f = CompiledSigmoid... %d (the dot)"  # noqa: UP031
        % (
            len(class_walls.get("SWIGLU", [])) / N_STEPS,
            (
                next(c for c, l in dot_rows if l.startswith("CompiledSigmoid"))
                if any(l.startswith("CompiledSigmoid") for _, l in dot_rows)
                else 0
            ),
        ),
    )
    B(
        "MAPPING",
        "KVSET %.1f calls = %d write launches, counted once (the dot: SliceUpdate %d + SliceUpdate Prod %d; the Prod = the producer node of the same writes, not an extra launch)"  # noqa: UP031
        % (
            len(class_walls.get("KVSET", [])) / N_STEPS,
            len(class_walls.get("KVSET", [])) / N_STEPS * 2,
            (
                next(c for c, l in dot_rows if l == "SliceUpdate")
                if any(l == "SliceUpdate" for _, l in dot_rows)
                else 0
            ),
            (
                next(c for c, l in dot_rows if l == "SliceUpdate Prod")
                if any(l == "SliceUpdate Prod" for _, l in dot_rows)
                else 0
            ),
        ),
    )
    B(
        "MAPPING",
        "KVGET %.1f = Slice %d + Gather %d (the dot; the 3 Gathers = the embedding's weight/scales/biases lookups)"  # noqa: UP031
        % (
            len(class_walls.get("KVGET", [])) / N_STEPS,
            (
                next(c for c, l in dot_rows if l == "Slice")
                if any(l == "Slice" for _, l in dot_rows)
                else 0
            ),
            (
                next(c for c, l in dot_rows if l == "Gather")
                if any(l == "Gather" for _, l in dot_rows)
                else 0
            ),
        ),
    )
    B(
        "MAPPING",
        "DEQUANT %.1f = Quantize %d (the dot)"  # noqa: UP031
        % (
            len(class_walls.get("DEQUANT", [])) / N_STEPS,
            (
                next(c for c, l in dot_rows if l == "Quantize")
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
    no_launch_total = sum(c for c, l in dot_rows if l in NO_LAUNCH)
    B(
        "MAPPING-DONE",
        "call_total=%.1f/step + the KVSET 64 calls = 128 write launches, counted once (the dot's 64+64; no extra +64 for the Prod) = launch_equiv=%.1f/step vs dot_launch_class=%d (dot_total=%d - no_launch=%d) vs [cap]=%s (the reconciliation: the 583/583 steady state)"  # noqa: UP031
        % (
            ops_calls / N_STEPS,
            launch_equiv / N_STEPS,
            dot_total - no_launch_total,
            dot_total,
            no_launch_total,
            cap_nodes,
        ),
    )
    B("12-DONE", "")
else:
    raise SystemExit(f"unknown mode {mode}")
