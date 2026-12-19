#!/usr/bin/env python3
"""ROUND 21: composition inside the application's graded prompt call.

CAP and REFINSTR are separate processes. CAP exports the dot histogram from
inside the generate_step prompt path. REFINSTR measures its own in-session
reference wall and the serialized wall, then reconciles the wrapped calls
against the CAP dot launch class. No build is performed.
"""

import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
os.chdir(REPO)
sys.path.insert(0, str(REPO / "harness"))

import f32_logits as f32
import mlx.core as mx
import mlx.nn as nn
import mlx_lm.models.phi3 as _phi3
import mlx_lm.models.rope_utils as _ru
import run as R

NO_LAUNCH = {
    "Transpose",
    "Reshape",
    "Split",
    "Broadcast",
    "Squeeze",
    "Flatten",
    "Unflatten",
}
_records = []
_enabled = [False]
call_shapes = []


def B(tag, msg):
    now = datetime.now(timezone.utc)
    print(
        "B-%s %s ts=%s.%03d"
        % (tag, msg, now.strftime("%H:%M:%S"), now.microsecond // 1000),
        flush=True,
    )


def sha_stream(tokens):
    return hashlib.sha256((" ".join(map(str, tokens)).encode())).hexdigest()[:16]


def _time_op(cls, fn, *args, **kwargs):
    if not _enabled[0]:
        return fn(*args, **kwargs)
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    t1 = time.perf_counter()
    try:
        mx.eval(out)
    except Exception:
        pass
    t2 = time.perf_counter()
    _records.append((cls, t1 - t0, t2 - t1))
    return out


def _wrap_mod(cls, mod):
    orig = mod.__call__

    def wrapper(self, *args, **kwargs):
        return _time_op(cls, lambda *a, **k: orig(self, *a, **k), *args, **kwargs)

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


model_src, mode, run = sys.argv[1], sys.argv[2], sys.argv[3]
if mode not in ("CAP", "REFINSTR"):
    raise SystemExit("MODE must be CAP or REFINSTR")
outdir = Path(os.environ.get("R21OUT", "/tmp/p132b"))
outdir.mkdir(parents=True, exist_ok=True)
model, tok, md = R.load_engine(model_src)
text = (REPO / "harness/battery/identity_prompt.txt").read_text()
ids = R.encode(tok, text, chat=True)
B(
    "21-START",
    "round 21 mode=%s run=%s prompt_tokens=%d wheel=%s" % (mode, run, len(ids), md),
)


def install_dot_observer(dotfile):
    lm = f32._lm_module(model)
    cls = type(lm)
    if not getattr(cls, "_f32_logits_wrapped", False):
        raise RuntimeError("the f32 wrapper is not installed")
    original_call = cls.__call__
    dot_done = False

    def observed(self, inputs, cache=None, **kwargs):
        nonlocal dot_done
        out = original_call(self, inputs, cache=cache, **kwargs)
        call_shapes.append(tuple(out.shape))
        if not dot_done and out.ndim == 3 and out.shape[1] > 1:
            mx.export_to_dot(str(dotfile), out)
            dot_done = True
        return out

    cls.__call__ = observed


def application_call(dotfile=None, clear=True):
    call_shapes.clear()
    if dotfile is not None:
        install_dot_observer(dotfile)
    t0 = time.perf_counter()
    tokens = R.identity_run(model, tok, ids, 1)
    wall = time.perf_counter() - t0
    if clear:
        mx.clear_cache()
    return wall, tokens, list(call_shapes)


if mode == "CAP":
    warm_wall, warm_tokens, _ = application_call()
    B(
        "CAP-WARMUP",
        "wall_ms=%.2f stream_sha=%s (unmeasured warmup)"
        % (warm_wall * 1000, sha_stream(warm_tokens)),
    )
    dotfile = outdir / ("prefill_run%s.dot" % run)
    cap_wall, cap_tokens, shapes = application_call(dotfile=dotfile)
    if not dotfile.is_file():
        raise RuntimeError("the in-call dot export did not produce a file")
    content = dotfile.read_text()
    labels = re.findall(r"label =\"([^\"]*)\"", content)
    hist = Counter(labels)
    dot_total = sum(hist.values())
    no_launch = sum(cnt for lab, cnt in hist.items() if lab in NO_LAUNCH)
    dot_launch_class = dot_total - no_launch
    data = {
        "dot_total": dot_total,
        "no_launch": no_launch,
        "dot_launch_class": dot_launch_class,
        "labels": dict(hist),
        "stream_sha": sha_stream(cap_tokens),
        "wall_ms": cap_wall * 1000,
        "call_shapes": shapes,
    }
    cap_json = outdir / "raw" / ("cap_run%s.json" % run)
    cap_json.write_text(json.dumps(data, sort_keys=True))
    for lab, cnt in sorted(hist.items(), key=lambda item: (-item[1], item[0])):
        B("CAP-DOT-LABEL", "%d %s" % (cnt, lab))
    B(
        "CAP-DONE",
        "dot_file=%s total_ops=%d no_launch=%d dot_launch_class=%d stream_sha=%s call_shapes=%s"
        % (
            dotfile,
            dot_total,
            no_launch,
            dot_launch_class,
            sha_stream(cap_tokens),
            shapes,
        ),
    )
    sys.exit(0)

# REFINSTR: warmup, in-session REF, then the serialized INSTR arm.
warm_wall, warm_tokens, _ = application_call()
B("WARMUP", "wall_ms=%.2f stream_sha=%s" % (warm_wall * 1000, sha_stream(warm_tokens)))
ref_wall, ref_tokens, ref_shapes = application_call()
B(
    "REF",
    "total=%.2f ms stream_sha=%s call_shapes=%s"
    % (ref_wall * 1000, sha_stream(ref_tokens), ref_shapes),
)
install()
_records.clear()
_enabled[0] = True
instr_wall, instr_tokens, instr_shapes = application_call(clear=False)
_enabled[0] = False
mx.clear_cache()
B(
    "INSTR",
    "total=%.2f ms stream_sha=%s call_shapes=%s"
    % (instr_wall * 1000, sha_stream(instr_tokens), instr_shapes),
)
B(
    "SHA-PAIR",
    "ref=%s instr=%s match=%s"
    % (sha_stream(ref_tokens), sha_stream(instr_tokens), ref_tokens == instr_tokens),
)
B(
    "WALL-PAIR",
    "ref_ms=%.2f instr_ms=%.2f instrument_cost_ms=%.2f (printed before the partition)"
    % (ref_wall * 1000, instr_wall * 1000, (instr_wall - ref_wall) * 1000),
)

cap_path = Path(os.environ.get("R21CAPJSON", ""))
if not cap_path.is_file():
    B("OPS-EXPECTED", "missing CAP json=%s" % cap_path)
    sys.exit(2)
cap = json.loads(cap_path.read_text())
ops_calls = len(_records)
kvset_calls = sum(1 for cls, _, _ in _records if cls == "KVSET")
launch_equiv = ops_calls + kvset_calls
ops_expected = cap["dot_launch_class"]
ops_coverage = launch_equiv / ops_expected * 100 if ops_expected else 0.0
B(
    "OPS-SEEN",
    "calls=%d kvset_calls=%d launch_equiv=%d (each KVSET call contributes its two write launches)"
    % (ops_calls, kvset_calls, launch_equiv),
)
B(
    "OPS-EXPECTED",
    "measured_dot_launch_class=%d raw_dot_total=%d no_launch=%d ops_coverage=%.2f%%"
    % (ops_expected, cap["dot_total"], cap["no_launch"], ops_coverage),
)

per_op_floor = (instr_wall - ref_wall) / ops_calls if ops_calls else 0.0
op_sum = sum(c + s for _, c, s in _records)
class_walls = defaultdict(list)
for cls, c, s in _records:
    class_walls[cls].append(c + s)
B(
    "FLOOR",
    "per_op_floor=%.2f us = (instr_ms - ref_ms) / wrapped_calls = (%.2f - %.2f) ms / %d; uniform per-call sync assumption"
    % (per_op_floor * 1e6, instr_wall * 1000, ref_wall * 1000, ops_calls),
)
B("TABLE-START", "serialized and floor-corrected rows; denominators named on each line")
fc_rows = {}
for cls in sorted(class_walls, key=lambda c: -sum(class_walls[c])):
    walls = class_walls[cls]
    n = len(walls)
    serialized = sum(walls)
    floor_corrected = max(0.0, serialized - per_op_floor * n)
    fc_rows[cls] = floor_corrected
    B(
        "TABLE",
        "%s n=%d serialized_ms=%.4f floor_corrected_ms=%.4f floor_x_n_us=%.2f"
        % (cls, n, serialized * 1000, floor_corrected * 1000, per_op_floor * n * 1e6),
    )
B("TABLE-DONE", "")
tot_fc = sum(fc_rows.values())
partition_coverage = tot_fc / ref_wall * 100 if ref_wall else 0.0
gate_ok = 85.0 <= ops_coverage <= 100.0 and 85.0 <= partition_coverage <= 100.0
B(
    "COVERAGE",
    "ops_seen=%d ops_expected=%d ops_coverage=%.2f%% fc_total_ms=%.4f ref_wall_ms=%.4f partition_coverage=%.2f%% gate=%s"
    % (
        launch_equiv,
        ops_expected,
        ops_coverage,
        tot_fc * 1000,
        ref_wall * 1000,
        partition_coverage,
        gate_ok,
    ),
)


def label_class(label):
    if label == "QuantizedMatmul":
        return "GEMM"
    if label == "Matmul":
        return "LMHEAD_M"
    if label == "AsType":
        return "LMHEAD_C"
    if label == "ScaledDotProductAttention":
        return "ATTN"
    if label == "RoPE":
        return "ROPE"
    if label == "RMSNorm":
        return "RMSNORM"
    if label == "Add":
        return "ADD"
    if label.startswith("CompiledSigmoid"):
        return "SWIGLU"
    if label in ("SliceUpdate", "SliceUpdate Prod"):
        return "KVSET"
    if label in ("Slice", "Gather"):
        return "KVGET"
    if label == "Quantize":
        return "DEQUANT"
    return None


outside = {
    lab: cnt
    for lab, cnt in cap["labels"].items()
    if lab not in NO_LAUNCH and label_class(lab) is None
}
B("OUTSIDE-LABELS", str(sorted(outside.items())))
B("NO-LAUNCH-LABELS", str(sorted(lab for lab in cap["labels"] if lab in NO_LAUNCH)))

if not gate_ok:
    B(
        "PARTITION-SUPPRESSED",
        "coverage outside the 85-100% band; no partition published",
    )
    B("READ", "INSTRUMENT_FINDING")
else:
    matrix = sum(class_walls.get("GEMM", [])) + sum(class_walls.get("LMHEAD_M", []))
    attn = sum(class_walls.get("ATTN", []))
    small_classes = set(class_walls) - {"GEMM", "LMHEAD_M", "ATTN"}
    small_op = sum(sum(class_walls.get(cls, [])) for cls in small_classes)
    staging = sum(class_walls.get("LMHEAD_C", [])) + sum(class_walls.get("DEQUANT", []))
    matrix_attn_pct = (matrix + attn) / ref_wall * 100 if ref_wall else 0.0
    B(
        "BUCKETS",
        "denominator=ref_wall_ms=%.4f matrix_attention_ms=%.4f (%.2f%%) small_op_ms=%.4f staging_ms=%.4f"
        % (
            (ref_wall * 1000),
            matrix * 1000,
            matrix_attn_pct,
            small_op * 1000,
            staging * 1000,
        ),
    )
    B(
        "PARTITION",
        "fc_total_ms=%.4f ref_wall_ms=%.4f coverage=%.2f%%; rows above are the published partition"
        % (tot_fc * 1000, ref_wall * 1000, partition_coverage),
    )
    if matrix_attn_pct >= 70.0:
        read = "MATRIX_ATTENTION_TARGET"
    elif small_op >= 0.030 or staging >= 0.030:
        candidates = small_classes if small_op >= staging else {"LMHEAD_C", "DEQUANT"}
        first = max(candidates, key=lambda cls: sum(class_walls.get(cls, [])))
        read = "SMALL_OP_OR_STAGING_TARGET:%s" % first
    else:
        read = "NO_PRE_REGISTERED_BUCKET"
    B("READ", read)

run_rc = 0 if ref_tokens == instr_tokens else 1
B("21-DONE", "run_rc=%d coverage_gate=%s" % (run_rc, gate_ok))
sys.exit(run_rc)
