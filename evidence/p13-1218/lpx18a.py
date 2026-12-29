#!/usr/bin/env python3
"""ROUND 18A (the cloudy ROUND 17 ruling, ORDER ROUND 18 item 18A): the
paired design on phi4-mini - ONE process, the model loaded ONCE, 10
REF/FIX pairs with the first-in-pair alternating, PREFILL only (the pure
model-call wall: the logits eval included, the generate_step wrapper
excluded - the class is consistent within the session). PER REP print:
the flag value read, the returned shape, the wall, the allocator active
bytes (rocm-smi GPU[0] used, bytes), and the first-token stream sha (the
argmax of the last-position logits - the greedy first token class; the
REF vs FIX sha must match within the pair, gate 3). PUBLISH: the
per-pair delta (FIX - REF) as median + mean with the SURVIVING PAIR COUNT
and the per-rep stream shas. If a REF rep dies, record the rep index and
the requested bytes - that is the capability finding, not a defect.
PRE-REGISTERED READS (printed before the run): paired median |delta| <= 1
ms = the fix is prefill-NEUTRAL, it becomes a memory/capability
deliverable and the speed target moves to the matrix + attention class;
FIX faster by >= 15 ms = the shape reduction carries most of the row and
the reading story revives; 1-15 ms = a trade the cloudy decides and
reports with both numbers against the 1.46% generation cost. NO speed
sentence beyond the paired deltas and no percentage against the anchor.
NO PR, NO battery, NO mistral re-run until the cloudy ruling.
usage: lpx18a.py <model_id> <model_src> <pairs>
"""

import hashlib
import os
import re as _re
import subprocess
import sys
import time
from datetime import UTC, datetime

os.chdir(os.path.expanduser("~/mlx-rocm"))
sys.path.insert(0, "harness")
import importlib.metadata as _md

import mlx.core as mx
import run as R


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


def vram_used():
    try:
        out = subprocess.run(
            ["/opt/rocm/bin/rocm-smi", "--showmeminfo", "vram"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        ).stdout
        m = _re.search(r"GPU\[0\]\s+: VRAM Total Used Memory \(B\): (\d+)", out)
        return int(m.group(1)) if m else -1
    except Exception:  # noqa: BLE001
        return -1


model_id, model_src, pairs = sys.argv[1], sys.argv[2], int(sys.argv[3])

B(
    "L18A-READS",
    "PRE-REGISTERED: paired median |delta| <= 1 ms = the fix is prefill-NEUTRAL, it becomes a memory/capability deliverable and the speed target moves to the matrix + attention class; FIX faster by >= 15 ms = the shape reduction carries most of the row and the reading story revives; 1-15 ms = a trade the cloudy decides and reports with both numbers against the 1.46% generation cost. NO speed sentence beyond the paired deltas and no percentage against the anchor.",
)

try:
    mlx_v = _md.version("mlx")
except Exception:  # noqa: BLE001
    mlx_v = "n/a"
try:
    lm_v = _md.version("mlx-lm")
except Exception:  # noqa: BLE001
    lm_v = "n/a"
B("L18A-ENV", f"venv={sys.prefix} mlx={mlx_v} mlx-lm={lm_v}")
import f32_logits

B(
    "L18A-FILE",
    f"the flag file the arm imports: {f32_logits.__file__} md5={md5_file(f32_logits.__file__)} tool_md5={md5_file(__file__)}",
)

os.environ.pop(
    "MLX_ROCM_LAST_POS_DEBUG", None
)  # the print overhead is off in the wall class
model, tok, md = R.load_engine(model_src)
B(
    "L18A-LOAD",
    "%s model loaded ONCE (%s) - %d REF/FIX pairs, the first-in-pair alternating, PREFILL only"  # noqa: UP031
    % (model_id, md, pairs),
)
text = open("harness/battery/identity_prompt.txt").read()  # noqa: SIM115
prefill_ids = R.encode(tok, text, chat=True)
ids = mx.array([prefill_ids], dtype=mx.int32)
B("L18A-PROMPT", "prefill_tokens=%d" % len(prefill_ids))  # noqa: UP031


def one_rep(arm, pair_idx, slot):
    if arm == "REF":
        os.environ.pop("MLX_ROCM_LAST_POS_LOGITS", None)
    else:
        os.environ["MLX_ROCM_LAST_POS_LOGITS"] = "1"
    flag_val = os.environ.get("MLX_ROCM_LAST_POS_LOGITS", "<absent>")
    t0 = time.perf_counter()
    try:
        logits = model(ids)
        mx.eval(logits)
    except RuntimeError as e:
        B(
            "L18A-REP-DIED",
            "pair=%d slot=%d arm=%s DIED: %s (the capability finding, not a defect - the rep index and the requested bytes recorded)"  # noqa: UP031
            % (pair_idx, slot, arm, str(e)[:200]),
        )
        return None
    wall = time.perf_counter() - t0
    shape = tuple(logits.shape)
    tok_id = int(mx.argmax(logits[:, -1, :], axis=-1)[0])
    sha = hashlib.sha256(("%d" % tok_id).encode()).hexdigest()[:16]  # noqa: UP031
    used = vram_used()
    B(
        "L18A-REP",
        "pair=%d slot=%d arm=%s flag=%s shape=%s wall_ms=%.1f vram_used_bytes=%d first_token_sha=%s"  # noqa: UP031
        % (pair_idx, slot, arm, flag_val, shape, wall * 1000, used, sha),
    )
    del logits
    return (wall, sha)


deltas = []
surviving = 0
for i in range(pairs):
    order = ["REF", "FIX"] if i % 2 == 0 else ["FIX", "REF"]
    rec = {}
    for slot, arm in enumerate(order):
        r = one_rep(arm, i, slot)
        if r is not None:
            rec[arm] = r
    if "REF" in rec and "FIX" in rec:
        d = rec["FIX"][0] - rec["REF"][0]
        deltas.append(d)
        surviving += 1
        match = rec["REF"][1] == rec["FIX"][1]
        B(
            "L18A-PAIR",
            "pair=%d delta_ms=%.1f (FIX - REF) stream_sha_match=%s (REF %s / FIX %s)"  # noqa: UP031
            % (i, d * 1000, match, rec["REF"][1], rec["FIX"][1]),
        )
    else:
        B("L18A-PAIR", "pair=%d INCOMPLETE (a rep died - the capability finding)" % i)  # noqa: UP031

if deltas:
    med = sorted(deltas)[len(deltas) // 2]
    mean = sum(deltas) / len(deltas)
    B(
        "L18A-SUMMARY",
        "surviving_pairs=%d/%d delta_ms: per_pair=%s median=%.1f mean=%.1f (the paired design, one state)"  # noqa: UP031
        % (
            surviving,
            pairs,
            ["%.1f" % (d * 1000) for d in deltas],
            med * 1000,
            mean * 1000,
        ),
    )
else:
    B(
        "L18A-SUMMARY",
        "surviving_pairs=0/%d - no pair completed (the capability finding)" % pairs,  # noqa: UP031
    )
B("L18A-DONE", "")
