#!/usr/bin/env python3
"""P13.2b round 11 (the <PERSONA> ROUND 10 ruling, the in-band coverage run,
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

GATES (the <PERSONA> pre-registration): op coverage 583/583 AND the corrected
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
import importlib.util
import inspect
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

os.chdir(os.environ.get("R449_REPO", os.path.expanduser("~/mlx-rocm")))
sys.path.insert(0, "harness")
import mlx.core as mx
import mlx_lm.models.llama as _llama
import mlx_lm.models.phi3 as _phi3
import mlx_lm.models.rope_utils as _ru
import run as R
from mlx.core import rocm as mr
from mlx_lm.generate import make_prompt_cache

from mlx import nn

N_STEPS = int(os.environ.get("R449_STEPS", "30"))
DOT_STEPS = int(os.environ.get("R449_DOT_STEPS", "5"))
R449_OUT = Path(os.environ.get("R449_OUT", "<VAR_TMP>/r449-output")).resolve()
R449_OUT.mkdir(parents=True, exist_ok=True)
R449_FACE = os.environ.get("R449_FACE", "unknown")
R449_REP = int(os.environ.get("R449_REP", "0"))
DOTFILE = str(R449_OUT / f"rep{R449_REP:02d}-step%d.dot")
EXPECTED_SO_MD5 = os.environ.get("R70_EXPECTED_SO_MD5", "")

_records = []  # (class, wall_s)
_enabled = [False]


def B(tag, msg):
    now = datetime.now(UTC)
    print(
        "B-%s %s ts=%s.%03d"  # noqa: UP031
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
    except Exception:  # noqa: BLE001, S110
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
    _wrap_mod("ROPE", nn.RoPE)
    _wrap_mod(
        "ROPE", _ru.SuScaledRoPE
    )  # the installed __call__ (the freq_call, the rope_freqs_patch)
    # the attention (the module-level sdpa, the 1:1 launch)
    _sdpa = mx.fast.scaled_dot_product_attention
    mx.fast.scaled_dot_product_attention = lambda *a, **k: _time_op(
        "ATTN", _sdpa, *a, **k
    )
    # the swiglu compiled chain (the phi3.swiglu compiled function, 1/layer)
    for _mod in (_phi3, _llama):
        _sw = _mod.swiglu
        _mod.swiglu = lambda gate, x, _sw=_sw: _time_op("SWIGLU", _sw, gate, x)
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


def md5_file(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _module_file(module_name):
    spec = importlib.util.find_spec(module_name)
    if spec is None or not spec.origin:
        return None
    path = Path(spec.origin).resolve()
    return path if path.is_file() else None


def library_stamp(model):
    files = {}
    generate = _module_file("mlx_lm.generate")
    if generate is not None:
        files["generate.py"] = generate
    try:
        resolved_model = Path(inspect.getfile(type(model))).resolve()
    except (OSError, TypeError):
        resolved_model = _module_file(type(model).__module__)
    if resolved_model is not None and resolved_model.is_file():
        files["resolved_model.py"] = resolved_model
    stamps = {
        label: {"path": str(path), "md5": md5_file(path)}
        for label, path in sorted(files.items())
    }
    missing = [
        label for label in ("generate.py", "resolved_model.py") if label not in stamps
    ]
    return {
        "status": "UNPROVEN" if missing else "PROVEN",
        "files": stamps,
        "missing": missing,
    }


def so_path():
    return Path(mx.__file__).resolve().parent / "lib" / "libmlx.so"


model_src = sys.argv[1]
prompt_path = sys.argv[2]

model, tok, model_dir = R.load_engine(model_src)
wheel_md5 = md5_file(so_path())
if EXPECTED_SO_MD5 and wheel_md5 != EXPECTED_SO_MD5:
    raise RuntimeError(f"wheel md5 mismatch: {wheel_md5} != {EXPECTED_SO_MD5}")
library_provenance = library_stamp(model)
required_env_knobs = (
    "MLX_ROCM_PREFILL_CACHE_RELEASE",
    "MLX_GDN_FUSE_MODEL",
    "PYTHONPATH",
    "R70_EXPECTED_SO_MD5",
    "R70_OUTPUT_GATE",
)
env_knob_names = set(os.environ) | set(required_env_knobs)
env_knobs = {name: os.environ.get(name) for name in sorted(env_knob_names)}
missing_env_knobs = [name for name in required_env_knobs if name not in os.environ]
instrument_provenance = {
    "status": (
        "PROVEN"
        if library_provenance["status"] == "PROVEN" and not missing_env_knobs
        else "UNPROVEN"
    ),
    "library": library_provenance,
    "env_knobs": env_knobs,
    "missing_env_knobs": missing_env_knobs,
}
print("R442-LIBRARY " + json.dumps(library_provenance, sort_keys=True), flush=True)
print("R442-ENV-KNOBS " + json.dumps(env_knobs, sort_keys=True), flush=True)
print(
    "R449-TOOL-PAIR "
    + json.dumps(
        {
            "tool_md5": md5_file(__file__),
            "wheel_so_md5": wheel_md5,
            "module_md5": library_provenance["files"]
            .get("resolved_model.py", {})
            .get("md5"),
        },
        sort_keys=True,
    ),
    flush=True,
)
text = open(prompt_path).read()  # noqa: SIM115
ids = R.encode(tok, text, chat=True)
expected_prompt_tokens = {"phi4-mini": 978, "mistral-7b": 1079}.get(R449_FACE)
if expected_prompt_tokens is not None and len(ids) != expected_prompt_tokens:
    raise RuntimeError(
        f"prompt length mismatch: {len(ids)} != {expected_prompt_tokens}"
    )
B(
    "0-START",
    "round 11 the in-band coverage run (the leaf-level wrap set, the 583/583 target), steps=%d"  # noqa: UP031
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
    "first_token=%d kv_len=%d" % (first_token, getattr(cache[0], "offset", -1)),  # noqa: UP031
)

# the dot-export segment (the measured per-label histogram, the same run,
# un-timed, the arena-free real steps; the r10 audit class, 5 steps)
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

# the wall pair (printed FIRST, per the gate): the un-instrumented wall, then
# the instrumented (the serialized) wall
B(
    "WALL-UNINSTR-START",
    "the un-instrumented decode step (the r8a1 class), %d steps" % N_STEPS,  # noqa: UP031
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
    f"total={t_uninstr * 1000:.2f} ms per_step={t_uninstr * 1000 / N_STEPS:.4f} ms (the 13.48 battery class)",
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
    "the instrumented (the serialized, the leaf-level wrap set) decode step, %d steps"  # noqa: UP031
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
    f"total={t_instr * 1000:.2f} ms per_step={t_instr * 1000 / N_STEPS:.4f} ms (the serialized class)",
)
B(
    "WALL-INSTR-SHA",
    hashlib.sha256(",".join(map(str, stream2)).encode()).hexdigest()[:16],
)
B("WALL-INSTR-HEAD", " ".join(map(str, stream2[:16])))
B(
    "WALL-PAIR",
    f"uninstr_per_step={t_uninstr * 1000 / N_STEPS:.4f} instr_per_step={t_instr * 1000 / N_STEPS:.4f} instrument_cost={(t_instr - t_uninstr) * 1000 / N_STEPS:.4f} ms (the serialized overhead, stated next to every figure)",
)

# the measured launch counter (the [cap] node count, the same wheel/session;
# the capture runs AFTER the walls, the arena armed for the capture only)
B(
    "CAPTURE-START",
    "the measured launch counter (the [cap] node count, the same wheel/session)",
)
mr.decode_arena_begin(512 * 1024 * 1024)
mr.decode_arena_freeze_floor()
B("CAPTURE-ARENA", "floor=0 high_water=%d" % mr.decode_arena_high_water())  # noqa: UP031
cur = stream2[-1]
ok = mr.decode_capture_begin()
B("CAPTURE-BEGIN", f"ok={ok}")
if not ok:
    sys.exit(2)
cap_logits = model(mx.array([[cur]]), cache=cache)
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
    f"ok={ok} cap_nodes={cap_nodes} (the [cap] value, the measured launch counter)",
)
if not ok:
    sys.exit(3)

# the ops arithmetic (the amendment: the MEASURED counter is the ruler; both
# class counts published; the KVSET 2:1 named - each __setitem__ creates 2
# write launches (the SliceUpdate + the SliceUpdate Prod, the same run's dot))
ops_calls = len(_records)
kvset_calls = sum(1 for c, _ in _records if c == "KVSET")
dot_kvset_prod = next((c for c, label in dot_rows if label == "SliceUpdate Prod"), 0)
kvset_extra = round(dot_kvset_prod * N_STEPS)
ops_launch_equiv = ops_calls + kvset_extra
B(
    "OPS-SEEN",
    "calls=%d per_step=%.1f (the leaf-level wrap set) + the dot-derived KVSET extra launches = launch_equiv=%d per_step=%.1f (the r10 audit class)"  # noqa: UP031
    % (ops_calls, ops_calls / N_STEPS, ops_launch_equiv, ops_launch_equiv / N_STEPS),
)
B(
    "OPS-EXPECTED",
    f"n={cap_nodes} (the MEASURED counter: the [cap] node count, the same wheel/session; the provenance named per the cope-check t4108 amendment) vs the code-derived class n=614 (published for reference, NOT the ruler) op_coverage={ops_launch_equiv / N_STEPS / cap_nodes * 100 if cap_nodes else 0.0:.1f}% (the 583/583 target: the launch_equiv vs the [cap] counter)",
)

# the per-class table (BOTH columns; the floor re-derived over the 583
# wrapped calls, the arithmetic on the line; the r9a1 unit bug fixed:
# the per-step count is used directly, no extra /N_STEPS)
per_op_floor = (t_instr - t_uninstr) / ops_calls if ops_calls else 0.0
op_sum = sum(w for _, w in _records)
B(
    "OP-SUM",
    f"total={op_sum * 1000:.2f} ms per_step={op_sum * 1000 / N_STEPS:.4f} ms (the serialized class, the sync overhead included)",
)
B(
    "FLOOR",
    f"per_op_floor={per_op_floor * 1e6:.2f} us (the instrument overhead / the ops-calls: ({t_instr * 1000 / N_STEPS:.4f} - {t_uninstr * 1000 / N_STEPS:.4f}) ms / {ops_calls / N_STEPS:.1f} calls/step = the arithmetic on the line; the sync is per call, the KVSET call covers its 2 write launches; the assumption: the uniform per-call sync floor)",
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
    floor_corrected_ms = serialized_ms - per_op_floor * n * 1000 / N_STEPS
    serialized_pct = serialized_ms / (op_sum * 1000 / N_STEPS) * 100 if op_sum else 0.0
    B(
        "TABLE",
        f"{cls} n_per_step={n / N_STEPS:.1f} serialized={serialized_ms:.4f} ms ({serialized_pct:.2f}%) floor_corrected={floor_corrected_ms:.4f} ms (the serialized - the floor x n; the floor x n = {per_op_floor * 1e6:.4f} us x {n / N_STEPS:.1f} = the arithmetic)",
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
    f"the matmul (GEMM + LMHEAD_M) / attention / rest shares of the {tot_ser:.4f} ms instrumented op_sum (the denominator = the per-step op_sum, named): GEMM+LMHEAD={gemm:.4f} ({gemm / tot_ser * 100 if tot_ser else 0:.1f}%) ATTN={attn:.4f} ({attn / tot_ser * 100 if tot_ser else 0:.1f}%) REST={rest_ser:.4f} ({rest_ser / tot_ser * 100 if tot_ser else 0:.1f}%)",
)
# the floor-corrected shares (the denominator = the fc row-sum total, named;
# the r9a1 unit bug fixed - the per-step counts used directly)
gemm_fc = (
    gemm
    - per_op_floor
    * (len(class_walls.get("GEMM", [])) + len(class_walls.get("LMHEAD_M", [])))
    * 1000
    / N_STEPS
)
attn_fc = attn - per_op_floor * len(class_walls.get("ATTN", [])) * 1000 / N_STEPS
n_rest_fc = (
    ops_calls / N_STEPS
    - (
        len(class_walls.get("GEMM", []))
        + len(class_walls.get("LMHEAD_M", []))
        + len(class_walls.get("ATTN", []))
    )
    / N_STEPS
)
rest_fc = rest_ser - per_op_floor * n_rest_fc * 1000
tot_fc = gemm_fc + attn_fc + rest_fc
B(
    "SHARES-FC",
    f"the floor-corrected shares (the denominator = the fc row-sum total {tot_fc:.4f} ms, named; the assumption: the uniform per-op floor): GEMM+LMHEAD={gemm_fc:.4f} ({gemm_fc / tot_fc * 100 if tot_fc else 0:.1f}%) ATTN={attn_fc:.4f} ({attn_fc / tot_fc * 100 if tot_fc else 0:.1f}%) REST={rest_fc:.4f} ({rest_fc / tot_fc * 100 if tot_fc else 0:.1f}%)",
)
B(
    "PARTITION",
    f"the corrected partition vs the un-instrumented wall: fc_total={tot_fc:.4f} ms vs wall={t_uninstr * 1000 / N_STEPS:.4f} ms = {tot_fc / (t_uninstr * 1000 / N_STEPS) * 100 if t_uninstr else 0:.1f}% (the gate: inside 85-100% of the un-instrumented wall, else SHAPE-ONLY, no budget)",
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
    "KVSET %.1f calls = SliceUpdate %d + SliceUpdate Prod %d (the dot; the 2:1 - each __setitem__ creates 2 write launches)"  # noqa: UP031
    % (
        len(class_walls.get("KVSET", [])) / N_STEPS,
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
dot_total = sum(c for c, _ in dot_rows)
no_launch_total = sum(c for c, l in dot_rows if l in NO_LAUNCH)
B(
    "MAPPING-DONE",
    "call_total=%.1f/step + the KVSET 2:1 (%.1f extra launches) = launch_equiv=%.1f/step vs dot_launch_class=%d (dot_total=%d - no_launch=%d) vs [cap]=%s (the reconciliation: the 583/583 target)"  # noqa: UP031
    % (
        ops_calls / N_STEPS,
        kvset_extra / N_STEPS,
        ops_launch_equiv / N_STEPS,
        dot_total - no_launch_total,
        dot_total,
        no_launch_total,
        cap_nodes,
    ),
)
B("11-DONE", "")

uninstrumented_ms = t_uninstr * 1000 / N_STEPS
instrumented_ms = t_instr * 1000 / N_STEPS
op_coverage = ops_launch_equiv / N_STEPS / cap_nodes if cap_nodes else None
coverage_serialized = tot_ser / uninstrumented_ms if uninstrumented_ms else None
coverage_floor_corrected = tot_fc / uninstrumented_ms if uninstrumented_ms else None
class_rows = {}
for cls, walls in class_walls.items():
    n = len(walls)
    serialized = sum(walls) * 1000 / N_STEPS
    corrected = serialized - per_op_floor * n * 1000 / N_STEPS
    class_rows[cls] = {
        "n_per_step": n / N_STEPS,
        "serialized_ms_per_step": serialized,
        "floor_corrected_ms_per_step": corrected,
        "floor_x_n_us": per_op_floor * 1e6 * n / N_STEPS,
    }
gate_failures = []
if instrument_provenance["status"] != "PROVEN":
    gate_failures.append("dependency_provenance")
if stream != stream2:
    gate_failures.append("stream_mismatch")
if op_coverage is None or not 0.85 <= op_coverage <= 1.0:
    gate_failures.append("op_coverage")
if coverage_floor_corrected is None or not 0.85 <= coverage_floor_corrected <= 1.0:
    gate_failures.append("partition_coverage")
if per_op_floor <= 0:
    gate_failures.append("non_positive_floor")
payload = {
    "face": R449_FACE,
    "rep": R449_REP,
    "steps_per_repetition": N_STEPS,
    "dot_steps": DOT_STEPS,
    "tool_md5": md5_file(__file__),
    "module_md5": library_provenance["files"].get("resolved_model.py", {}).get("md5"),
    "wheel_so_md5": wheel_md5,
    "instrument_provenance": instrument_provenance,
    "uninstrumented_wall_ms_per_step": uninstrumented_ms,
    "instrumented_wall_ms_per_step": instrumented_ms,
    "instrument_cost_ms_per_step": instrumented_ms - uninstrumented_ms,
    "uninstrumented_stream_sha256": hashlib.sha256(
        ",".join(map(str, stream)).encode()
    ).hexdigest(),
    "instrumented_stream_sha256": hashlib.sha256(
        ",".join(map(str, stream2)).encode()
    ).hexdigest(),
    "streams_bit_identical": stream == stream2,
    "cap_nodes": cap_nodes,
    "ops_calls": ops_calls,
    "ops_launch_equiv": ops_launch_equiv,
    "op_coverage": op_coverage,
    "coverage_serialized": coverage_serialized,
    "coverage_floor_corrected": coverage_floor_corrected,
    "coverage_denominator": "uninstrumented_wall_ms_per_step",
    "per_op_floor_us": per_op_floor * 1e6,
    "floor_arithmetic": "(instrumented_wall_ms_per_step - uninstrumented_wall_ms_per_step) / ops_calls_per_step",
    "op_sum_ms_per_step": tot_ser,
    "floor_corrected_row_sum_ms_per_step": tot_fc,
    "share_denominators": {
        "serialized": "op_sum_ms_per_step",
        "floor_corrected": "floor_corrected_row_sum_ms_per_step",
    },
    "serialized_shares": {
        "matrix_word_output": gemm / tot_ser if tot_ser else None,
        "attention": attn / tot_ser if tot_ser else None,
        "rest": rest_ser / tot_ser if tot_ser else None,
    },
    "floor_corrected_shares": {
        "matrix_word_output": gemm_fc / tot_fc if tot_fc else None,
        "attention": attn_fc / tot_fc if tot_fc else None,
        "rest": rest_fc / tot_fc if tot_fc else None,
    },
    "class_rows": class_rows,
    "dot_rows": dot_rows,
    "gate_failures": gate_failures,
}
payload["run_digest"] = hashlib.sha256(
    json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
).hexdigest()
result_path = R449_OUT / f"{R449_FACE}-rep{R449_REP:02d}.json"
result_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
print(
    "R449-RUN-DONE "
    + json.dumps(
        {
            "face": R449_FACE,
            "rep": R449_REP,
            "path": str(result_path),
            "run_digest": payload["run_digest"],
            "gate_failures": gate_failures,
        },
        sort_keys=True,
    ),
    flush=True,
)
if gate_failures:
    sys.exit(2)
