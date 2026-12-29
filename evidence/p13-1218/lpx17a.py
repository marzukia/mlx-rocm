#!/usr/bin/env python3
"""ROUND 17A (the cloudy ROUND 16 ruling, item ORDER ROUND 17): the clean
phi4-mini pair, one arm per process, REF FIRST in a fresh process. BOTH
arms print:
- the venv path + the wheel version + the so md5 + the tool md5 + the
  flag file md5 (the gate-2 class);
- the allocator state BEFORE the model call (the rocm-smi VRAM used/total;
  the dcache peak comes from the wheel's exit [qmm-dcache-stats] line,
  banked in the same log - the substitution named: the wheel does not
  expose its dcache counters before the first call);
- the logits allocation bytes (the returned shape x the f32 itemsize) -
  the cloudy memory finding: the unfixed path materialises (1,978,200064)
  f32 = 783 MB per prompt step, the fixed path ~0.8 MB;
- the export_to_dot histogram of the prefill forward, the export moved
  BEFORE mx.eval so the histogram actually counts (total_ops, Matmul +
  QuantizedMatmul, the no-launch views - the r14 CAP class order);
- the prefill wall med3 (the epref class) + the decode leg med3 (the
  w3decode class);
- the output stream sha per arm + the rc per arm (the runner).
PRE-REGISTERED READS (printed before the run): REF lands and FIX is within
3 ms of it = the 90 ms attribution is confirmed dead and the prefill
target moves to the matrix + attention class (the cloudy reality test is
the next order); FIX drops >= 20 ms = the 43% story lives and the lpxa1
pair was wrong. NO speed sentence beyond the paired deltas and no
percentage against the anchor. NO PR, NO battery, NO mistral re-run until
the cloudy ruling.
usage: lpx17a.py <model_id> <model_src> <ARM: REF|FIX> <dot_out>
"""

import hashlib
import os
import subprocess
import sys
import time
from datetime import UTC, datetime

os.chdir(os.path.expanduser("~/mlx-rocm"))
sys.path.insert(0, "harness")
import importlib.metadata as _md
import re as _re
from collections import Counter as _Counter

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


def vram():
    try:
        out = subprocess.run(
            ["/opt/rocm/bin/rocm-smi", "--showmeminfo", "vram", "--csv"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        ).stdout
        used = [l for l in out.splitlines() if "Used Memory" in l]
        total = [l for l in out.splitlines() if "Total Memory" in l]
        return "used={} total={}".format(
            used[0].split(",")[-1].strip() if used else "?",
            total[0].split(",")[-1].strip() if total else "?",
        )
    except Exception as e:  # noqa: BLE001
        return f"rocm-smi unavailable: {e}"


model_id, model_src, arm, dot_out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
assert arm in ("REF", "FIX"), "ARM must be REF | FIX"

B(
    "L17A-READS",
    "PRE-REGISTERED: REF lands and FIX is within 3 ms of it = the 90 ms attribution is confirmed dead and the prefill target moves to the matrix + attention class (the cloudy reality test is the next order); FIX drops >= 20 ms = the 43% story lives and the lpxa1 pair was wrong. NO speed sentence beyond the paired deltas and no percentage against the anchor.",
)

try:
    mlx_v = _md.version("mlx")
except Exception:  # noqa: BLE001
    mlx_v = "n/a"
try:
    lm_v = _md.version("mlx-lm")
except Exception:  # noqa: BLE001
    lm_v = "n/a"
B("L17A-ENV", f"venv={sys.prefix} mlx={mlx_v} mlx-lm={lm_v}")
import f32_logits

B(
    "L17A-FILE",
    f"the flag file the arm imports: {f32_logits.__file__} md5={md5_file(f32_logits.__file__)} tool_md5={md5_file(__file__)}",
)
B(
    "L17A-ALLOC-BEFORE",
    f"the allocator state BEFORE the model call: rocm-smi VRAM {vram()} (the dcache peak comes from the wheel's exit [qmm-dcache-stats] line, banked in this log - the substitution named)",
)

os.environ.pop(
    "MLX_ROCM_LAST_POS_DEBUG", None
)  # the print overhead is off in the wall class
os.environ.pop("MLX_ROCM_LAST_POS_LOGITS", None)
if arm == "FIX":
    os.environ["MLX_ROCM_LAST_POS_LOGITS"] = "1"
B(
    "L17A-ARM",
    "arm={} face={} flag_env={}".format(
        arm, model_id, os.environ.get("MLX_ROCM_LAST_POS_LOGITS", "<absent>")
    ),
)

model, tok, md = R.load_engine(model_src)
B("L17A-LOAD", f"{model_id} model loaded ({md})")
text = open("harness/battery/identity_prompt.txt").read()  # noqa: SIM115
prefill_ids = R.encode(tok, text, chat=True)
B("L17A-PROMPT", "prefill_tokens=%d" % len(prefill_ids))  # noqa: UP031

# the shape probe + the logits allocation bytes + the dot export BEFORE eval
ids = mx.array([prefill_ids], dtype=mx.int32)
logits = model(ids)
nbytes = 1
for d in logits.shape:
    nbytes *= int(d)
nbytes *= 4  # f32 itemsize
B(
    "L17A-SHAPE",
    "the returned logits shape=%s allocation_bytes=%d (%.1f MB, the f32 class; the cloudy memory finding: the unfixed path materialises ~783 MB per prompt step, the fixed path ~0.8 MB)"  # noqa: UP031
    % (tuple(logits.shape), nbytes, nbytes / 1e6),
)
mx.export_to_dot(
    dot_out, logits
)  # BEFORE mx.eval (the r14 CAP class order - the ROUND 16 defect fix)
mx.eval(logits)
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
    "L17A-DOT",
    "the export_to_dot histogram (BEFORE eval): total_ops=%d Matmul+QuantizedMatmul=%d no_launch_views=%d labels=%s"  # noqa: UP031
    % (total, matmul, no_launch, sorted(hist.items(), key=lambda kv: -kv[1])[:12]),
)

# the prefill wall med3 + the stream sha
R.identity_run(model, tok, prefill_ids, 8)
walls, streams = [], []
for i in range(3):
    t0 = time.perf_counter()
    stream = R.identity_run(model, tok, prefill_ids, 1)
    walls.append(time.perf_counter() - t0)
    streams.append(stream)
B(
    "L17A-PREFILL",
    "walls_ms={} median={:.1f} min={:.1f} stream_shas={}".format(
        ["%.1f" % (w * 1000) for w in walls],
        sorted(walls)[1] * 1000,
        min(walls) * 1000,
        [sha_stream(s) for s in streams],
    ),
)

# the decode leg med3 + the stream sha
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
B(
    "L17A-DECODE",
    "walls_ms={} median={:.2f} min={:.2f} stream_sha={}".format(
        ["%.2f" % (w * 1000) for w in dwalls],
        sorted(dwalls)[1] * 1000,
        min(dwalls) * 1000,
        sha_stream(stream),
    ),
)
B("L17A-DONE", f"arm={arm} face={model_id}")
