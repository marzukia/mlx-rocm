#!/usr/bin/env python3
"""ROUND 17B (the cloudy ROUND 16 ruling, ORDER ROUND 17): llama31-8b,
DECODE ONLY, three arms to price the wrapper:
(i)   A = the library WITHOUT the change (the unpatched f32_logits module,
      loaded from the git-history copy - the unpatched install EXISTS in
      git history, f577236^:harness/f32_logits.py, grep count 0);
(ii)  B = patched with the flag off;
(iii) C = patched with the flag on.
All three arms load the engine with the auto-wrap disabled
(MLX_ROCM_F32_LOGITS=0) and wrap MANUALLY with the chosen module, so the
arms differ ONLY in the wrapper variant + the flag. n=5 pure decode steps
per arm (the w3decode class: the 8 warmup + the med5, the prefill excluded
from the timed region). ROTATED arm order across rounds (ABC/BCA/CAB) -
the claim is under 2% and the decode floor is 0.4%. ONE result file per
run; the stream sha per arm (all three must match); the venv + wheel md5
per arm. The debug print is OFF (the print overhead would pollute a <2%
claim).
PRE-REGISTERED READS (printed before the run): flag-on slower than BOTH
other arms by more than that round's own spread = the flag branch itself
is the cost and the fix must come out of the per-call path (a code read at
the wrapper first); flag-off differs from unpatched = the install carries
a cost independent of the flag, and the read moves to the patch site.
NO speed sentence beyond the paired deltas and no percentage against the
anchor. NO PR, NO battery, NO mistral re-run until the cloudy ruling.
usage: lpx17b.py <model_id> <model_src> <VARIANT: A|B|C> <ROUND: 1|2|3> <unpatched_module_path>
"""

import hashlib
import importlib.util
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


model_id, model_src, variant, rnd, unpatched_path = (
    sys.argv[1],
    sys.argv[2],
    sys.argv[3],
    sys.argv[4],
    sys.argv[5],
)
assert variant in ("A", "B", "C"), "VARIANT must be A | B | C"
N_MEAS = 5

B(
    "L17B-READS",
    "PRE-REGISTERED: flag-on slower than BOTH other arms by more than that round's own spread = the flag branch itself is the cost and the fix must come out of the per-call path (a code read at the wrapper first); flag-off differs from unpatched = the install carries a cost independent of the flag, and the read moves to the patch site. NO speed sentence beyond the paired deltas and no percentage against the anchor.",
)

# the auto-wrap is disabled for ALL THREE arms; the chosen module wraps manually
os.environ["MLX_ROCM_F32_LOGITS"] = "0"
os.environ.pop("MLX_ROCM_LAST_POS_DEBUG", None)
os.environ.pop("MLX_ROCM_LAST_POS_LOGITS", None)

if variant == "A":
    spec = importlib.util.spec_from_file_location(
        "f32_logits_unpatched", unpatched_path
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    flag_note = "unpatched module (git history f577236^)"
else:
    import f32_logits as mod

    if variant == "C":
        os.environ["MLX_ROCM_LAST_POS_LOGITS"] = "1"
    flag_note = "patched module, flag={}".format(
        os.environ.get("MLX_ROCM_LAST_POS_LOGITS", "<absent>")
    )

try:
    mlx_v = _md.version("mlx")
except Exception:  # noqa: BLE001
    mlx_v = "n/a"
try:
    lm_v = _md.version("mlx-lm")
except Exception:  # noqa: BLE001
    lm_v = "n/a"
B(
    "L17B-ENV",
    "variant={} round={} venv={} mlx={} mlx-lm={} so_md5={} tool_md5={} module_md5={} ({})".format(
        variant,
        rnd,
        sys.prefix,
        mlx_v,
        lm_v,
        md5_file(sys.prefix + "/lib/python3.14/site-packages/mlx/lib/libmlx.so"),
        md5_file(__file__),
        md5_file(mod.__file__),
        flag_note,
    ),
)

model, tok, md = R.load_engine(model_src)  # the auto-wrap is off; wrap manually below
mod.wrap_f32_logits(model)
B(
    "L17B-LOAD",
    f"{model_id} model loaded + the {variant} wrapper applied manually",
)
text = open("harness/battery/identity_prompt.txt").read()  # noqa: SIM115
prefill_ids = R.encode(tok, text, chat=True)
B(
    "L17B-PROMPT",
    "prefill_tokens=%d (the decode leg only; the prefill builds the cache, outside the timed region)"  # noqa: UP031
    % len(prefill_ids),
)

out = mx.array(list(prefill_ids), dtype=mx.int32)
stream = None
for i in range(8):  # the warm (the w3decode class)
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


walls = [dstep() for _ in range(N_MEAS)]
med = sorted(walls)[N_MEAS // 2]
B(
    "L17B-RESULT",
    "variant=%s round=%s walls_ms=%s median=%.2f min=%.2f (n=%d, the med5 class) stream_sha=%s (all three arms must match)"  # noqa: UP031
    % (
        variant,
        rnd,
        ["%.2f" % (w * 1000) for w in walls],
        med * 1000,
        min(walls) * 1000,
        N_MEAS,
        sha_stream(stream),
    ),
)
B("L17B-DONE", f"variant={variant} round={rnd}")
