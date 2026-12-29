#!/usr/bin/env python3
"""ROUND 20: the graded identity_run region, REF/FIX alternating pairs.

One process loads phi4-mini once. The timed region is the battery's
identity_run class with one generated token. The output gate separately
records the full eight-token identity generation and a checksum over the
last-position logits. The observer records call-time flags and returned
shapes without debug prints inside the timed region.
"""

import hashlib
import importlib.metadata as _md
import math
import os
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
os.chdir(REPO)
sys.path.insert(0, str(REPO / "harness"))

import f32_logits as f32
import mlx.core as mx
import run as R
from mlx_lm.generate import generate_step

OUTPUT_TOKENS = 8
PAIRS = 5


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


def sha_stream(tokens):
    return hashlib.sha256(" ".join(map(str, tokens)).encode()).hexdigest()[:16]


model_id, model_src = sys.argv[1], sys.argv[2]
B(
    "L20-READS",
    "PRE-REGISTERED: WIN = paired median saving >= 20 ms; NO EFFECT = <= 10 ms; 10-20 ms = PARTIAL; REGRESSION = fixed arm slower by >= 10 ms. No percentage against the anchor.",
)
os.environ.pop("MLX_ROCM_LAST_POS_DEBUG", None)
os.environ.pop("MLX_ROCM_LAST_POS_LOGITS", None)

try:
    mlx_v = _md.version("mlx")
except Exception:  # noqa: BLE001
    mlx_v = "n/a"
try:
    lm_v = _md.version("mlx-lm")
except Exception:  # noqa: BLE001
    lm_v = "n/a"

model, tok, md = R.load_engine(model_src)
B("L20-LOAD", f"{model_id} model loaded ONCE ({md})")

# Observe the already-installed f32 wrapper without changing its arithmetic.
lm = f32._lm_module(model)
cls = type(lm)
if not getattr(cls, "_f32_logits_wrapped", False):
    raise RuntimeError("the f32 wrapper is not installed on the loaded model")
original_call = cls.__call__
call_records = []


def observed_call(self, inputs, cache=None, **kw):
    flag = os.environ.get("MLX_ROCM_LAST_POS_LOGITS", "<absent>")
    out = original_call(self, inputs, cache=cache, **kw)
    call_records.append((flag, tuple(out.shape)))
    return out


cls.__call__ = observed_call
B("L20-OBSERVER", "call-time flag and returned-shape recording installed")

text = (REPO / "harness/battery/identity_prompt.txt").read_text()
prefill_ids = R.encode(tok, text, chat=True)
B(
    "L20-PROMPT",
    "prefill_tokens=%d output_gate_tokens=%d pairs=%d"  # noqa: UP031
    % (len(prefill_ids), OUTPUT_TOKENS, PAIRS),
)

so_path = Path(mx.__file__).resolve().parent / "lib" / "libmlx.so"
so_md5 = md5_file(so_path)
module_md5 = md5_file(f32.__file__)
tool_md5 = md5_file(__file__)
for arm in ("REF", "FIX"):
    B(
        "L20-ENV",
        f"arm={arm} venv={sys.prefix} so_md5={so_md5} mlx={mlx_v} mlx-lm={lm_v} module_md5={module_md5} tool_md5={tool_md5}",
    )


def set_arm(arm):
    if arm == "REF":
        os.environ.pop("MLX_ROCM_LAST_POS_LOGITS", None)
    else:
        os.environ["MLX_ROCM_LAST_POS_LOGITS"] = "1"


def full_generation(arm):
    set_arm(arm)
    call_records.clear()
    out = mx.array(list(prefill_ids), dtype=mx.int32)
    tokens = []
    for token, _ in generate_step(out, model, max_tokens=OUTPUT_TOKENS):
        tokens.append(int(token))
    return tokens


def checksum_probe(arm):
    set_arm(arm)
    call_records.clear()
    ids = mx.array([prefill_ids], dtype=mx.int32)
    logits = model(ids)
    last = logits[:, -1, :]
    mx.eval(last)
    arr = np.array(last)
    digest = hashlib.sha256(arr.tobytes()).hexdigest()
    shape = tuple(last.shape)
    del logits, last, arr
    return digest, shape


def output_gate(arm):
    tokens = full_generation(arm)
    digest, shape = checksum_probe(arm)
    B(
        "L20-OUTPUT",
        "arm=%s generated_token_ids=%s count=%d logits_sha256=%s last_logits_shape=%s timed_stream_sha=%s"  # noqa: UP031
        % (arm, tokens, len(tokens), digest, shape, sha_stream(tokens)),
    )
    return tokens, digest


ref_tokens, ref_checksum = output_gate("REF")
fix_tokens, fix_checksum = output_gate("FIX")
output_ok = ref_tokens == fix_tokens and ref_checksum == fix_checksum
B(
    "L20-OUTPUT-GATE",
    f"token_ids_match={ref_tokens == fix_tokens} logits_checksum_match={ref_checksum == fix_checksum} pass={output_ok}",
)

arm_ok = {"REF": True, "FIX": True}
completed = {"REF": 0, "FIX": 0}


def requested_bytes(records):
    if not records:
        return len(prefill_ids) * len(tok) * 4
    return max(math.prod(shape) * 4 for _, shape in records)


def timed_rep(arm, pair, slot):
    set_arm(arm)
    call_records.clear()
    before = mx.get_active_memory()
    t0 = time.perf_counter()
    try:
        R.identity_run(model, tok, prefill_ids, 1)
    except Exception as e:  # noqa: BLE001
        wall = time.perf_counter() - t0
        after = mx.get_active_memory()
        records = list(call_records)
        arm_ok[arm] = False
        B(
            "L20-REP-DIED",
            "pair=%d slot=%d arm=%s wall_ms=%.2f requested_bytes=%d active_before_bytes=%d active_after_bytes=%d error=%s"  # noqa: UP031
            % (
                pair,
                slot,
                arm,
                wall * 1000,
                requested_bytes(records),
                before,
                after,
                str(e).replace("\n", " ")[:300],
            ),
        )
        return None
    wall = time.perf_counter() - t0
    after = mx.get_active_memory()
    records = list(call_records)
    completed[arm] += 1
    flag = (
        records[0][0]
        if records
        else os.environ.get("MLX_ROCM_LAST_POS_LOGITS", "<absent>")
    )
    shapes = [shape for _, shape in records]
    B(
        "L20-REP",
        "pair=%d slot=%d arm=%s flag=%s returned_shapes=%s wall_ms=%.2f active_before_bytes=%d active_after_bytes=%d active_delta_bytes=%d"  # noqa: UP031
        % (pair, slot, arm, flag, shapes, wall * 1000, before, after, after - before),
    )
    return wall


savings = []
pair_records = []
for pair in range(PAIRS):
    order = ("REF", "FIX") if pair % 2 == 0 else ("FIX", "REF")
    rec = {}
    for slot, arm in enumerate(order):
        wall = timed_rep(arm, pair, slot)
        if wall is not None:
            rec[arm] = wall
    if "REF" in rec and "FIX" in rec:
        saving = rec["REF"] - rec["FIX"]
        savings.append(saving)
        pair_records.append((pair, saving))
        B(
            "L20-PAIR",
            "pair=%d saving_ms=%.2f fix_minus_ref_ms=%.2f regression=%s"  # noqa: UP031
            % (pair, saving * 1000, -saving * 1000, saving <= -0.010),
        )
    else:
        B(
            "L20-PAIR",
            "pair=%d INCOMPLETE (an arm died; the finding is recorded)" % pair,  # noqa: UP031
        )

if savings:
    med = statistics.median(savings)
    sem = (
        statistics.stdev(savings) / math.sqrt(len(savings)) if len(savings) > 1 else 0.0
    )
    classification = (
        "WIN" if med >= 0.020 else "NO EFFECT" if med <= 0.010 else "PARTIAL"
    )
    regression_pairs = [pair for pair, saving in pair_records if saving <= -0.010]
    B(
        "L20-SUMMARY",
        "surviving_pairs=%d/%d paired_savings_ms=%s median_saving_ms=%.2f sem_ms=%.2f class=%s regression_pairs=%s"  # noqa: UP031
        % (
            len(savings),
            PAIRS,
            ["%.2f" % (s * 1000) for s in savings],
            med * 1000,
            sem * 1000,
            classification,
            regression_pairs,
        ),
    )
else:
    B("L20-SUMMARY", "surviving_pairs=0/%d - no pair completed" % PAIRS)  # noqa: UP031

for arm in ("REF", "FIX"):
    B(
        "L20-ARM-RC",
        "arm=%s rc=%d survived=%d/%d"  # noqa: UP031
        % (
            arm,
            0 if arm_ok[arm] and completed[arm] == PAIRS else 1,
            completed[arm],
            PAIRS,
        ),
    )

run_rc = 0 if output_ok and all(arm_ok.values()) and len(savings) == PAIRS else 1
B("L20-DONE", "run_rc=%d output_gate_pass=%s" % (run_rc, output_ok))  # noqa: UP031
sys.exit(run_rc)
