#!/usr/bin/env python3
"""ROUND 16 SWITCH-PROOF PRINT (the cloudy 03:26Z GO ruling): the print that
decides whether lpxa1's 3.3 ms is a win or a null. One arm per process,
REF (flag off) vs FIX (flag on), phi4-mini + llama31-8b. EVERY arm prints,
in this order:
(1) the venv path;
(2) the model-file path + md5 of the file the flag lives in - the module
    the battery actually imports (f32_logits.__file__), PLUS the
    site-packages check (the cloudy premise: no f32_logits module exists
    in site-packages; the import resolves to the repo tree file);
(3) the grep count of the flag string inside that file;
(4) the flag VALUE as read at call time (the f32_logits debug print,
    MLX_ROCM_LAST_POS_DEBUG=1: B-LPXDBG-CALL / B-LPXDBG-RETURN);
(5) the logits SHAPE the model call returned (the shape probe);
(6) the prefill wall, 3 reps, median (the epref class) + the decode leg
    for the same pair (the w3decode class, the pure decode step med3);
(7) the export_to_dot histogram of the prefill forward (the Matmul count
    and the no-launch views, counted not assumed - the r14 CAP class);
(8) the output stream sha per arm (the REF/FIX match gate, gate 3).
ONE result file per run; rc printed per arm in the runner's session.log.
PRE-REGISTERED READS (printed before the run):
(a) FIX returns (1,1,V) and the wall stays ~160 ms = the work reduction is
    real but small and the 90 ms attribution is DEAD - then the prefill
    target moves to the GEMM/attention class (63.2 + 40.8 ms);
(b) FIX still returns (1,978,V) = the flag is inert, the 3.3 ms is a NULL
    wearing a result, and NO battery re-runs until the wiring is proven;
(c) grep count 0 in the installed file = the wheel running the arm never
    contained the change - an execution defect, that arm is VOID.
GATES: same wheel and venv in both arms (md5 printed per arm); the streams
must match or it is a finding, not a result; NO speed sentence beyond the
paired deltas and no percentage against the anchor.
usage: lpxprint.py <model_id> <model_src> <ARM: REF|FIX> <dot_out>
"""

import hashlib
import os
import sys
import time
from datetime import UTC, datetime

os.chdir(os.path.expanduser("~/mlx-rocm"))
sys.path.insert(0, "harness")
import importlib.metadata as _md

import mlx.core as mx
import run as R
from mlx_lm.generate import generate_step


def B(tag, msg):
    now = datetime.now(UTC)
    print(
        "B-%s %s ts=%s.%03d"  # noqa: UP031
        % (tag, msg, now.strftime("%H:%M:%S"), now.microsecond // 1000),
        flush=True,
    )


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_stream(toks):
    return hashlib.sha256(" ".join(map(str, toks)).encode()).hexdigest()[:16]


model_id, model_src, arm, dot_out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
assert arm in ("REF", "FIX"), "ARM must be REF | FIX"

B(
    "LPXPRINT-READS",
    "PRE-REGISTERED (printed before the run): (a) FIX returns (1,1,V) and the wall stays ~160 ms = the work reduction is real but small and the 90 ms attribution is DEAD - then the prefill target moves to the GEMM/attention class (63.2 + 40.8 ms); (b) FIX still returns (1,978,V) = the flag is inert, the 3.3 ms is a NULL wearing a result, and NO battery re-runs until the wiring is proven; (c) grep count 0 in the installed file = the wheel running the arm never contained the change - an execution defect, that arm is VOID. GATES: same wheel and venv in both arms (md5 printed per arm); the streams must match or it is a finding, not a result; NO speed sentence beyond the paired deltas and no percentage against the anchor.",
)

# (1) the venv path + the wheel version surface
try:
    mlx_v = _md.version("mlx")
except Exception:  # noqa: BLE001
    mlx_v = "n/a"
try:
    lm_v = _md.version("mlx-lm")
except Exception:  # noqa: BLE001
    lm_v = "n/a"
B(
    "LPXPRINT-ENV",
    f"(1) venv={sys.prefix} mlx={mlx_v} mlx-lm={lm_v} (the gate-2 print class)",
)

# (2)+(3) the model-file the flag lives in: the module the battery imports,
# plus the site-packages check (the cloudy premise)
import f32_logits

mod_file = f32_logits.__file__
B(
    "LPXPRINT-FILE",
    f"(2) the flag file the arm imports: {mod_file} md5={md5_file(mod_file)}",
)
sp = sys.prefix + "/lib/python3.14/site-packages"
import glob as _glob

sp_hits = _glob.glob(sp + "/**/f32_logits*", recursive=True)
B(
    "LPXPRINT-SITEPKG",
    "(2b) the site-packages check: f32_logits modules in site-packages = %d %s (the cloudy premise was site-packages; the import resolves to the repo tree file)"  # noqa: UP031
    % (len(sp_hits), sp_hits),
)
flag_count = open(mod_file).read().count("MLX_ROCM_LAST_POS_LOGITS")  # noqa: SIM115
B(
    "LPXPRINT-GREP",
    "(3) the grep count of the flag string inside that file = %d (read (c): count 0 = the arm never contained the change, VOID)"  # noqa: UP031
    % flag_count,
)

# the arm flag: REF = flag absent (the flag-absent control), FIX = flag on;
# the debug print on in both (the call-time read control)
os.environ["MLX_ROCM_LAST_POS_DEBUG"] = "1"
if arm == "REF":
    os.environ.pop("MLX_ROCM_LAST_POS_LOGITS", None)
else:
    os.environ["MLX_ROCM_LAST_POS_LOGITS"] = "1"
B(
    "LPXPRINT-ARM",
    "arm={} face={} flag_env={} debug=1 (the flag value is read at call time by the wrapper, the B-LPXDBG lines)".format(
        arm, model_id, os.environ.get("MLX_ROCM_LAST_POS_LOGITS", "<absent>")
    ),
)

model, tok, md = R.load_engine(model_src)
B("LPXPRINT-LOAD", f"{model_id} model loaded ({md})")
text = open("harness/battery/identity_prompt.txt").read()  # noqa: SIM115
prefill_ids = R.encode(tok, text, chat=True)
B(
    "LPXPRINT-PROMPT",
    "prefill_tokens=%d (the frozen 13.48 battery, the identity prompt class)"  # noqa: UP031
    % len(prefill_ids),
)

# (5) the shape probe + (7) the dot histogram of the prefill forward
ids = mx.array([prefill_ids], dtype=mx.int32)
logits = model(ids)
mx.eval(logits)
B(
    "LPXPRINT-SHAPE",
    f"(5) the logits SHAPE the model call returned = {tuple(logits.shape)} (read (a)/(b): (1,1,V) = the last-position-only path active; (1,978,V) = the flag inert)",
)
mx.export_to_dot(dot_out, logits)
import re as _re
from collections import Counter as _Counter

with open(dot_out) as f:
    content = f.read()
hist = _Counter(_re.findall(r"label =\"([^\"]*)\"", content))
total = sum(hist.values())
no_launch_labels = (
    "Transpose",
    "Broadcast",
    "Reshape",
    "Split",
    "Squeeze",
    "Flatten",
    "Unflatten",
)
no_launch = sum(v for k, v in hist.items() if k in no_launch_labels)
matmul = hist.get("Matmul", 0) + hist.get("QuantizedMatmul", 0)
B(
    "LPXPRINT-DOT",
    "(7) the export_to_dot histogram of the prefill forward: total_ops=%d Matmul+QuantizedMatmul=%d no_launch_views=%d (the no-launch class: %s) labels=%s (counted not assumed)"  # noqa: UP031
    % (
        total,
        matmul,
        no_launch,
        no_launch_labels,
        sorted(hist.items(), key=lambda kv: -kv[1])[:12],
    ),
)

# (6) the prefill wall, 3 reps, median (the epref class) + the stream sha
R.identity_run(model, tok, prefill_ids, 8)  # the warmup, unmeasured
walls, streams = [], []
for i in range(3):
    t0 = time.perf_counter()
    stream = R.identity_run(model, tok, prefill_ids, 1)
    walls.append(time.perf_counter() - t0)
    streams.append(stream)
med = sorted(walls)[1]
B(
    "LPXPRINT-PREFILL",
    "(6) the prefill wall: walls_ms={} median={:.1f} min={:.1f} (3 reps, the med3 class) stream_shas={} (8)".format(
        ["%.1f" % (w * 1000) for w in walls],
        med * 1000,
        min(walls) * 1000,
        [sha_stream(s) for s in streams],
    ),
)

# (6b) the decode leg for the same pair (the w3decode class)
out = mx.array(list(prefill_ids), dtype=mx.int32)
stream = None
for i in range(8):
    g = generate_step(out, model, max_tokens=2)
    next(g)
    t2, lp2 = next(g)
    mx.eval(lp2)
    if i == 7:
        stream = [int(t2)]


def dstep():
    g = generate_step(out, model, max_tokens=2)
    next(g)
    t0 = time.perf_counter()
    _t2, lp2 = next(g)
    mx.eval(lp2)
    return time.perf_counter() - t0


dwalls = [dstep() for i in range(3)]
dmed = sorted(dwalls)[1]
B(
    "LPXPRINT-DECODE",
    "(6b) the decode leg: walls_ms={} median={:.2f} min={:.2f} (the pure decode step med3, the prefill excluded) stream_sha={} (8)".format(
        ["%.2f" % (w * 1000) for w in dwalls],
        dmed * 1000,
        min(dwalls) * 1000,
        sha_stream(stream),
    ),
)
B("LPXPRINT-DONE", f"arm={arm} face={model_id}")
