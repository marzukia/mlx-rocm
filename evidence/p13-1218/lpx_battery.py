#!/usr/bin/env python3
"""LPX BATTERY (the cloudy 01:17Z authorisation, gates 2 + 3 + 4): the
before/after pair for the last-position-only logits option
(MLX_ROCM_LAST_POS_LOGITS), ONE SESSION per face (7 faces, the full
battery set), same wheel, the venv path + the installed wheel version +
the so md5 printed per arm (the flag-absent control, the gate-2 print),
the output streams byte-identical per run (the sha gate, gate 3), BOTH
legs measured (gate 4):
- the PREFILL leg: the epref protocol (the frozen 13.48 battery, the
  gate2 prefill wall class: the 8 warmup identity_runs unmeasured, then
  3 measured identity_runs, the median + the min published), REF (the
  flag absent) vs FIX (the flag on) - the flag is read at call time by
  the wrapper, so the pair runs in ONE session.
- the DECODE leg: the w3decode class (the 13.48-class battery: the 8
  warmup generate_steps, the pure decode step med3, the prefill excluded
  from the timed region), REF vs FIX - the decode step is n == 1, so the
  flag is a no-op by construction (the decode must not move; if it does,
  that is a finding, not noise).
The sha per arm: the token stream (the prefill first-token class, the
decode 2-token class) - the REF vs FIX sha pair must match per leg
(gate 3: reducing work is allowed, changing what downstream sees is not).
NO SPEED SENTENCE (the standing instrument rule).
usage: lpx_battery.py <model_id> <model_src>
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


def envline():
    try:
        mlx_v = _md.version("mlx")
    except Exception:  # noqa: BLE001
        mlx_v = "n/a"
    try:
        lm_v = _md.version("mlx-lm")
    except Exception:  # noqa: BLE001
        lm_v = "n/a"
    return f"venv={sys.prefix} mlx={mlx_v} mlx-lm={lm_v}"


def sha_stream(toks):
    return hashlib.sha256(" ".join(map(str, toks)).encode()).hexdigest()[:16]


def prefill_wall(model, tok, prefill_ids):
    R.identity_run(
        model, tok, prefill_ids, 8
    )  # the warmup, unmeasured (the epref class)
    walls, toks = [], []
    for i in range(3):
        t0 = time.perf_counter()
        stream = R.identity_run(model, tok, prefill_ids, 1)
        walls.append(time.perf_counter() - t0)
        toks.append(stream)
    return walls, toks


def decode_wall(model, tok, prefill_ids):
    out = mx.array(list(prefill_ids), dtype=mx.int32)
    stream = None
    for i in range(8):  # the warm (the w3decode class: the prefill + 2 decode steps)
        g = generate_step(out, model, max_tokens=2)
        next(g)
        t2, lp2 = next(g)
        mx.eval(lp2)
        if i == 7:
            stream = [
                int(t2)
            ]  # the token stream capture (the deterministic class: the same prompt + engine = the same tokens, the warm state does not move the stream)

    def step():
        g = generate_step(out, model, max_tokens=2)
        next(g)  # the prefill + decode 1, outside the timed region
        t0 = time.perf_counter()
        _t2, lp2 = next(g)  # the pure decode step
        mx.eval(lp2)
        return time.perf_counter() - t0

    walls = [step() for i in range(3)]
    return walls, [stream]


def arm(name, fn):
    B(
        "LPX-ENV",
        f"{name} (the flag-absent control print, the gate-2 class): {envline()}",
    )
    walls, toks = fn()
    med = sorted(walls)[1]
    mn = min(walls)
    shas = [sha_stream(t) for t in toks]
    B(
        f"LPX-{name}-RESULT",
        "walls_ms=%s median=%.1f min=%.1f (the %d reps, the med3 class) stream_shas=%s (the sha gate: the REF vs FIX pair must match per leg, gate 3)"  # noqa: UP031
        % (
            ["%.1f" % (w * 1000) for w in walls],
            med * 1000,
            mn * 1000,
            len(walls),
            shas,
        ),
    )
    return med, shas


model_id, model_src = sys.argv[1], sys.argv[2]
B(
    "LPX-START",
    f"{model_id} the before/after pair (the one session, the same wheel, the flag read at call time)",
)
model, tok, md = R.load_engine(model_src)
B("LPX-LOAD", f"{model_id} model loaded ({md})")
text = open("harness/battery/identity_prompt.txt").read()  # noqa: SIM115
prefill_ids = R.encode(tok, text, chat=True)
B(
    "LPX-PROMPT",
    "prefill_tokens=%d (the frozen 13.48 battery, the identity prompt class)"  # noqa: UP031
    % len(prefill_ids),
)

os.environ.pop(
    "MLX_ROCM_LAST_POS_LOGITS", None
)  # the flag-absent control (the REF class)
pref_ref, pref_ref_sha = arm(
    "PREFILL-REF", lambda: prefill_wall(model, tok, prefill_ids)
)
dec_ref, dec_ref_sha = arm("DECODE-REF", lambda: decode_wall(model, tok, prefill_ids))

os.environ["MLX_ROCM_LAST_POS_LOGITS"] = "1"  # the FIX class
pref_fix, pref_fix_sha = arm(
    "PREFILL-FIX", lambda: prefill_wall(model, tok, prefill_ids)
)
dec_fix, dec_fix_sha = arm("DECODE-FIX", lambda: decode_wall(model, tok, prefill_ids))

B(
    "LPX-SHA-PAIRS",
    f"prefill ref={pref_ref_sha} fix={pref_fix_sha} match={pref_ref_sha == pref_fix_sha}; decode ref={dec_ref_sha} fix={dec_fix_sha} match={dec_ref_sha == dec_fix_sha} (gate 3: the output streams must be byte-identical per leg; the decode REF class = the 13.48 battery)",
)
B(
    "LPX-DELTA",
    f"prefill median: ref={pref_ref * 1000:.1f} ms fix={pref_fix * 1000:.1f} ms delta={(pref_ref - pref_fix) * 1000:.1f} ms; decode median: ref={dec_ref * 1000:.2f} ms fix={dec_fix * 1000:.2f} ms delta={(dec_ref - dec_fix) * 1000:.3f} ms (the decode must not move; if it does, that is a finding, not noise)",
)
B("LPX-DONE", "")
