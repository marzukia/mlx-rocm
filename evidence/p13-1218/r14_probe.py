#!/usr/bin/env python3
"""P13.2b round 14 (the cloudy 22:37:53 re-rank + the t4110 audit gap
finding): the serialized instrument on the PREFILL phase of phi4-mini,
2 runs, each with its own in-session reference arm (the standing
control: every arm session runs its own REF arm - the r13a1 design
miss, banked), the measured launch count per prefill step (the [cap]
counter, the same wheel/session), the coverage line required inside
85-100% BEFORE any prefill partition is published. THE AUDIT GAP: the
repo carries ZERO tracked prefill-side run output (p131/p133 exist as
tools with no banked raws) - the graded target currently has no
partition at all; this session re-fires the unbanked p133 shape work
(the separate p133 arm, the same wheel/session class) rather than
reusing its numbers.
THE HBM CONSTRAINT (the r14a1-a4 findings, named): the dcache build
adds 11.5 GB on the first prefill (the 16 GB card is ~14.5 GB after
one prefill + clear); the 4th prefill overflows (the no-arena capture
fails at 98 KB); the 2 GB arena window fails (hipMalloc VRAM
exhausted); the 512 MB decode arena overflows on the prefill graph.
THE DESIGN: <= 3 prefills per process, the no-arena capture on the
2nd prefill (the warm dcache, the steady-state count):
- the CAP process: the warmup prefill (the 1st, the one-time costs,
  unmeasured) + the CAP prefill (the 2nd, under the capture, the warm
  dcache, the steady-state [cap] count).
- the REFINSTR process: the warmup prefill (the 1st) + the REF
  prefill (the 2nd, the in-session reference arm, the un-instrumented
  wall) + the INSTR prefill (the 3rd, the serialized wall). The wall
  pair = REF vs INSTR (both warm, the same KV state 0 -> 978, the
  in-session REF arm).
NO SPEED SENTENCE (the standing instrument rule).
usage: r14_probe.py <model> <prompt> <MODE> <run>
MODE in CAP | REFINSTR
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
from mlx_lm.generate import make_prompt_cache

from mlx import nn

N_PREFILL = 1
mode = sys.argv[3]
run = sys.argv[4]

_records = []
_enabled = [False]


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
        mx.eval(out)  # the sync (the serialized class)
    except Exception:  # noqa: BLE001, S110
        pass
    t2 = time.perf_counter()
    _records.append((cls, t1 - t0, t2 - t1))
    return out


def _wrap_mod(cls, mod):
    orig = mod.__call__

    def wrapper(self, *a, **k):
        return _time_op(cls, lambda *a2, **k2: orig(self, *a2, **k2), *a, **k)

    mod.__call__ = wrapper


def install():
    _wrap_mod("GEMM", nn.QuantizedLinear)
    _wrap_mod("RMSNORM", nn.RMSNorm)
    _wrap_mod("ROPE", _ru.SuScaledRoPE)
    _sdpa = mx.fast.scaled_dot_product_attention
    mx.fast.scaled_dot_product_attention = lambda *a, **k: _time_op(
        "ATTN", _sdpa, *a, **k
    )
    _sw = _phi3.swiglu
    _phi3.swiglu = lambda gate, x: _time_op("SWIGLU", _sw, gate, x)
    _mm = mx.matmul
    mx.matmul = lambda *a, **k: _time_op("LMHEAD_M", _mm, *a, **k)
    _arr_cls = type(mx.array([1.0]))
    _ast = _arr_cls.astype
    _arr_cls.astype = lambda self, *a, **k: _time_op(
        "LMHEAD_C", lambda s, *a2, **k2: _ast(s, *a2, **k2), self, *a, **k
    )
    _os = _arr_cls.__setitem__
    _arr_cls.__setitem__ = lambda self, key, value: _time_op(
        "KVSET", lambda s, k, v: _os(s, k, v), self, key, value
    )
    _og = _arr_cls.__getitem__
    _arr_cls.__getitem__ = lambda self, key: _time_op(
        "KVGET", lambda s, k: _og(s, k), self, key
    )
    _oa = _arr_cls.__add__
    _arr_cls.__add__ = lambda self, other: _time_op(
        "ADD", lambda s, o: _oa(s, o), self, other
    )
    _dq = mx.dequantize
    mx.dequantize = lambda *a, **k: _time_op("DEQUANT", _dq, *a, **k)


def _prefill(cache, tag, dotfile=None):
    B(f"{tag}-START", "the prefill (the fresh cache, the KV state 0 -> 978)")
    t0 = time.perf_counter()
    logits = model(mx.array([ids]), cache=cache)
    if dotfile:
        mx.export_to_dot(
            dotfile, logits
        )  # the steady-state dot histogram (the warm dcache, the no-build class)
    mx.eval(logits)
    t = time.perf_counter() - t0
    first = int(mx.argmax(logits[0, -1]))
    kv = getattr(cache[0], "offset", -1)
    B(
        f"{tag}",
        "total=%.2f ms per_step=%.4f ms first_token=%d kv_len=%d sha=%s"  # noqa: UP031
        % (
            t * 1000,
            t * 1000 / N_PREFILL,
            first,
            kv,
            hashlib.sha256(("%d,%d" % (first, kv)).encode()).hexdigest()[:16],  # noqa: UP031
        ),
    )
    mx.metal.clear_cache()  # the pool reclaim between arms (the r14a3 HBM-full finding)
    return t, first, kv


model_src = sys.argv[1]
prompt_path = sys.argv[2]

model, tok, md = R.load_engine(model_src)
text = open(prompt_path).read()  # noqa: SIM115
ids = R.encode(tok, text, chat=True)
B(
    "0-START",
    "round 14 the serialized instrument on the PREFILL phase, mode=%s run=%s, prompt_tokens=%d (the <= 3 prefills per process, the HBM constraint, the r14a1-a4 findings named)"  # noqa: UP031
    % (mode, run, len(ids)),
)

if mode == "CAP":
    # the CAP prefill (the 1st: the export_to_dot per-label histogram, the
    # r10 audit class - the measured dot counter; the no-capture path -
    # the r14a6/a7 findings named: the no-eval capture fails (the
    # end_record requires the eval), the with-eval capture overflows the
    # HBM (the dcache build 11.5 GB + the activation 2 GB > the 17 GB
    # card); the dot export is CPU-side, the normal prefill eval, no
    # capture buffer)
    cache_cap = make_prompt_cache(model, max_kv_size=None)
    B(
        "CAP-START",
        "the measured launch count per prefill step (the export_to_dot per-label histogram, the r10 audit class, the same wheel/session, the no-capture path)",
    )
    cap_logits = model(mx.array([ids]), cache=cache_cap)
    dotfile = "/tmp/p132b/r14a{}/prefill_run{}.dot".format(
        os.environ.get("R14ATT", "7"),
        run,
    )
    mx.export_to_dot(dotfile, cap_logits)
    with open(dotfile) as f:
        content = f.read()
    labels = re.findall(r"label =\"([^\"]*)\"", content)
    hist = Counter(labels)
    mx.eval(cap_logits)
    B(
        "CAP-DOT-TOTAL",
        "total_ops=%d (the measured dot counter, the prefill forward, the 978-token prompt class)"  # noqa: UP031
        % sum(hist.values()),
    )
    for lab, cnt in sorted(hist.items(), key=lambda x: (-x[1], x[0])):
        B("CAP-DOT-LABEL", "%d %s" % (cnt, lab))  # noqa: UP031
    B("CAP-KV", "kv_len=%d" % getattr(cache_cap[0], "offset", -1))  # noqa: UP031
    # the warmup prefill (the 2nd: the dcache warm check, the steady-state
    # class - the dot histogram here is the steady-state [cap] equivalent
    # (the warm dcache, the no-build class); it also confirms the 2nd
    # prefill fits without the capture buffer, the r14a5 class)
    _prefill(
        make_prompt_cache(model, max_kv_size=None),
        "WARMUP",
        dotfile="/tmp/p132b/r14a{}/prefill_steady_run{}.dot".format(
            os.environ.get("R14ATT", "8"), run
        ),
    )
    with open(
        "/tmp/p132b/r14a{}/prefill_steady_run{}.dot".format(
            os.environ.get("R14ATT", "8"), run
        )
    ) as f:
        content = f.read()
    labels = re.findall(r"label =\"([^\"]*)\"", content)
    hist2 = Counter(labels)
    B(
        "CAP-STEADY-TOTAL",
        "total_ops=%d (the steady-state measured dot counter, the 2nd prefill, the warm dcache, the no-build class - the [cap] equivalent for the coverage line)"  # noqa: UP031
        % sum(hist2.values()),
    )
    for lab, cnt in sorted(hist2.items(), key=lambda x: (-x[1], x[0])):
        B("CAP-STEADY-LABEL", "%d %s" % (cnt, lab))  # noqa: UP031
    B("CAP-DONE", "")

elif mode == "REFINSTR":
    # the warmup prefill (the 1st: the one-time costs, unmeasured)
    _prefill(make_prompt_cache(model, max_kv_size=None), "WARMUP")
    # the in-session REFERENCE arm (the 2nd: the standing control - every
    # arm session runs its own REF arm; the warm state, the fresh cache)
    t_ref, ref_first, ref_kv = _prefill(
        make_prompt_cache(model, max_kv_size=None), "REF"
    )
    ref_sha = hashlib.sha256(("%d,%d" % (ref_first, ref_kv)).encode()).hexdigest()[:16]  # noqa: UP031
    # the instrumented prefill (the 3rd: the serialized, the leaf-level
    # wrap set; the warm state, the fresh cache, the same KV state)
    cache_instr = make_prompt_cache(model, max_kv_size=None)
    install()
    _records.clear()
    _enabled[0] = True
    B(
        "INSTR-START",
        "the instrumented (the serialized, the leaf-level wrap set) prefill (the fresh cache, the warm state)",
    )
    t0 = time.perf_counter()
    instr_logits = model(mx.array([ids]), cache=cache_instr)
    mx.eval(instr_logits)
    t_instr = time.perf_counter() - t0
    _enabled[0] = False
    instr_first = int(mx.argmax(instr_logits[0, -1]))
    instr_kv = getattr(cache_instr[0], "offset", -1)
    instr_sha = hashlib.sha256(
        ("%d,%d" % (instr_first, instr_kv)).encode()  # noqa: UP031
    ).hexdigest()[:16]
    B(
        "INSTR",
        "total=%.2f ms per_step=%.4f ms first_token=%d kv_len=%d sha=%s (the serialized class)"  # noqa: UP031
        % (
            t_instr * 1000,
            t_instr * 1000 / N_PREFILL,
            instr_first,
            instr_kv,
            instr_sha,
        ),
    )
    B(
        "SHA-PAIR",
        f"ref={ref_sha} instr={instr_sha} (the standing instrument rule: the sha pair must match before the walls are compared)",
    )
    B(
        "WALL-PAIR",
        f"ref_per_step={t_ref * 1000 / N_PREFILL:.4f} instr_per_step={t_instr * 1000 / N_PREFILL:.4f} instrument_cost={(t_instr - t_ref) * 1000 / N_PREFILL:.4f} ms (the serialized overhead, stated next to every figure)",
    )

    # the ops arithmetic (the KVSET 2:1 fixed: the 64 calls = 128 write
    # launches, counted ONCE - the dot's 64+64 are the two halves, the Prod
    # is the producer node of the same writes, NOT an extra +64 on top)
    ops_calls = len(_records)
    kvset_calls = sum(1 for c, _, _ in _records if c == "KVSET")
    kvset_launches = kvset_calls * 2
    launch_equiv = ops_calls - kvset_calls + kvset_launches
    B(
        "OPS-SEEN",
        "calls=%d (the leaf-level set, the call total published) + KVSET: the calls = %d write launches, counted once (no extra +64 for the Prod) -> launch_equiv=%d"  # noqa: UP031
        % (ops_calls, kvset_launches, launch_equiv),
    )
    # the measured launch count comes from the CAP process (the same
    # wheel/session, the r10 audit dot counter class - the no-capture
    # path, the r14a6/a7 findings named); the coverage line = the
    # launch_equiv vs the dot launch class (the total - the no-launch
    # views), computed by the analysis
    B(
        "OPS-EXPECTED",
        "the measured launch count is in the CAP process log (the export_to_dot per-label histogram, the r10 audit class, the same wheel/session, the no-capture path); the coverage line = the launch_equiv vs the dot launch class (the total - the no-launch views), computed by the analysis",
    )

    # the per-class table (the serialized column, the prefill context; the
    # partition is published ONLY if the coverage gate is in band)
    op_sum = sum(c + s for _, c, s in _records)
    B(
        "OP-SUM",
        "total=%.2f ms (the serialized class, the sync overhead included)"
        % (op_sum * 1000),
    )
    class_walls = defaultdict(list)
    for cls, c, s in _records:
        class_walls[cls].append(c + s)
    B(
        "TABLE-START",
        "the per-class serialized column (the prefill context; the partition is published ONLY if the coverage gate is in band)",
    )
    for cls in sorted(class_walls, key=lambda c: -sum(class_walls[c])):
        ws = class_walls[cls]
        n = len(ws)
        serialized_ms = sum(ws) * 1000 / N_PREFILL
        per_call_us = (sum(ws) / n * 1e6) if n else 0.0
        B(
            "TABLE",
            "%s n=%d serialized=%.4f ms per_call=%.2f us"  # noqa: UP031
            % (cls, n, serialized_ms, per_call_us),
        )
    B("TABLE-DONE", "")
    B("14-DONE", "")
else:
    raise SystemExit(f"unknown mode {mode}")
