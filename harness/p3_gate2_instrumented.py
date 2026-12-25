#!/usr/bin/env python3
"""P3 (cloudy t4105, 12-18): instrument INSIDE THE REAL DRIVER PROCESS.
The driver's gate2 loop (run.py:461-490) ALTERNATES the two measurement
loops: per iteration it times the region (identity_run(..., 1)) AND then
times a full generation (identity_run(..., 512)), three times each - every
region measure is preceded by a full 512-token decode generation plus its
allocator/cache churn. The reconstructions (P1B/P1C/P2B) measured three
regions back to back and never interleaved a full generation. This
instrument keeps the call order byte-identical (the same streams, the same
gate1 (set_pin=False, as the driver), the same 1x8 warmup, the same
identity_run(..., 1) region, the same identity_run(..., 512) full runs)
and adds the piece measurement (the P1B instrumented region: the 977-chunk,
the 1-token step, the first decode enqueue, the first-token sync, the
residue) before each region measure, printed per measure into the run's
own log (C15). The per-run json (the unique file, the H1 fix) carries the
per-measure data.
PRE-REGISTERED READ (cloudy, written before the run, no third branch):
(a) the in-driver region lands ~173 and the pieces sum to it -> the 25 ms
is inside the driver's own region and the piece carrying >10 ms is the
named defect and the top software target;
(b) the in-driver region lands ~150 with instrumentation on while the
uninstrumented driver prints ~173 -> the instrumentation perturbs the
number (the observer class), the 25 ms lives in what the timing calls
disturb (the async-eval backlog is the named candidate), and that is the
defect in our path.
'State' is not an answer, and no machine framing rides in the root-cause
line."""

import functools
import json
import os
import sys
import time

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(root, "harness"))
os.chdir(root)
import battery_driver as BD
import mlx.core as mx
import run as R
from mlx_lm.generate import (
    DEFAULT_QUANTIZED_KV_START,
    generation_stream,
    greedy_sampler,
    make_prompt_cache,
    maybe_quantize_kv_cache,
)

model_id, model_src = "phi4-mini", "models/Phi-4-mini-instruct-q8full"
out_dir = "/tmp/p3"
run_tag = "p3-phi4-mini-1"
os.makedirs(out_dir, exist_ok=True)

t0 = time.time()
model, tok, md = R.load_engine(model_src)
load_s = time.time() - t0
text = (R.BATTERY / "identity_prompt.txt").read_text()
full_ids = R.encode(tok, text, chat=True)
id128_prompt, _seg = R.chat_closed_ids(tok, text, 128)
L = len(full_ids)
CHUNK = L - 1  # the 977-token chunk (the total-1 rule, generate.py:434)
print("P3 PROMPT TOKS: %d CHUNK: %d" % (L, CHUNK), flush=True)

quantize_cache_fn = functools.partial(
    maybe_quantize_kv_cache,
    quantized_kv_start=DEFAULT_QUANTIZED_KV_START,
    kv_group_size=64,
    kv_bits=None,
)

out = mx.array(full_ids, dtype=mx.int32)


def region_wall():
    # the driver's exact timed region (run.py:463-468)
    t0 = time.perf_counter()
    R.identity_run(model, tok, full_ids, 1)
    return time.perf_counter() - t0


def instrumented_region():
    # the exact generate_step sequence, with the sub-boundaries measured
    # (the P1B instrument, the stream-context fix: the model calls run in
    # the battery's generation_stream context - the dequant-cache key
    # carries the construction-time stream index, so a manual call outside
    # the context creates a second key set (the P1B attempt-2 OOM class))
    prompt_cache = make_prompt_cache(model, max_kv_size=None)
    with mx.stream(generation_stream):
        t0 = time.perf_counter()
        processed = out[:CHUNK]
        logits = model(processed[None], cache=prompt_cache)
        quantize_cache_fn(prompt_cache)
        mx.eval([c.state for c in prompt_cache])
        mx.clear_cache()
        t_chunk = time.perf_counter() - t0
        # the 1-token step (the 978th token, the _step work)
        t1 = time.perf_counter()
        logits = model(out[CHUNK : CHUNK + 1][None], cache=prompt_cache)
        quantize_cache_fn(prompt_cache)
        logprobs = logits[:, -1, :] - mx.logsumexp(logits[:, -1, :], keepdims=True)
        y = greedy_sampler(logprobs)
        mx.async_eval(y, logprobs)
        t_step = time.perf_counter() - t1
        # the first decode step (the n=0 next_y, enqueued)
        t2 = time.perf_counter()
        next_logits = model(y[None], cache=prompt_cache)
        quantize_cache_fn(prompt_cache)
        next_logprobs = next_logits[:, -1, :] - mx.logsumexp(
            next_logits[:, -1, :], keepdims=True
        )
        next_y = greedy_sampler(next_logprobs)
        mx.async_eval(next_y, next_logprobs)
        t_decode1 = time.perf_counter() - t2
        # the first token's sync
        t3 = time.perf_counter()
        mx.eval(y)
        t_sync = time.perf_counter() - t3
        # the async-eval residue (the explicit drain of the pending decode 1)
        t4 = time.perf_counter()
        mx.eval(next_y)
        t_residue = time.perf_counter() - t4
    return t_chunk, t_step, t_decode1, t_sync, t_residue


# the driver's EXACT pre-gate2 sequence (battery_driver.py main): the
# streams + the gate1 (set_pin=False, as the driver)
R.identity_run(model, tok, id128_prompt, 512)
R.identity_run(model, tok, full_ids, 512)
g1 = R.gate1(
    model,
    tok,
    model_id,
    512,
    set_pin=False,
    chat=True,
    lengths={"id128": 128, "idfull": None},
)
print(
    "P3-GATE1 %s"
    % [{"length": g["length"], "identity": g["identity"], "ok": g["ok"]} for g in g1],
    flush=True,
)

# the driver's EXACT gate2 loop (run.py:461-490): the 1x8 warmup + the
# 3x [region(1), full(512)] alternation - the region measure is the
# instrumented pieces + the battery-exact cross-check, the full runs are
# the driver's own (the alternation kept exactly as the driver does it)
measures = []
R.identity_run(model, tok, full_ids, 8)  # the gate2's warmup, unmeasured
for i in range(3):
    c, s, d1, sy, res = instrumented_region()
    r = region_wall()
    f0 = time.perf_counter()
    R.identity_run(model, tok, full_ids, 512)
    fw = time.perf_counter() - f0
    measures.append(
        {
            "i": i,
            "chunk_ms": round(c * 1000, 4),
            "step_ms": round(s * 1000, 4),
            "decode1_ms": round(d1 * 1000, 4),
            "sync_ms": round(sy * 1000, 4),
            "residue_ms": round(res * 1000, 4),
            "instr_total_ms": round((c + s + sy) * 1000, 4),
            "region_ms": round(r * 1000, 4),
            "remainder_ms": round(r * 1000 - (c + s + sy) * 1000, 4),
            "full_wall_s": round(fw, 4),
        }
    )
    print(
        "P3-MEASURE-%d region=%.4f chunk=%.4f step=%.4f decode1=%.4f sync=%.4f residue=%.4f instr_total=%.4f remainder=%.4f | full_wall=%.4f"
        % (
            i,
            r * 1000,
            c * 1000,
            s * 1000,
            d1 * 1000,
            sy * 1000,
            res * 1000,
            (c + s + sy) * 1000,
            r * 1000 - (c + s + sy) * 1000,
            fw,
        ),
        flush=True,
    )

# the med3 of the driver's own region (the battery-exact, in the driver
# process) + the med3 pieces (each piece separately)
W_region = sorted(m["region_ms"] for m in measures)[1]
W_chunk = sorted(m["chunk_ms"] for m in measures)[1]
W_step = sorted(m["step_ms"] for m in measures)[1]
W_decode1 = sorted(m["decode1_ms"] for m in measures)[1]
W_sync = sorted(m["sync_ms"] for m in measures)[1]
W_residue = sorted(m["residue_ms"] for m in measures)[1]
remainder = W_region - (W_chunk + W_step + W_sync)
print(
    "P3-REGION (the driver's own region, in the driver process, med3) W=%.4f ms (the uninstrumented driver P2: 173.1; the reconstructions P1B/P1C/P2B: 148.8/149.4/151.57)"
    % W_region,
    flush=True,
)
print(
    "P3-PIECES med3 chunk=%.4f step=%.4f decode1=%.4f sync=%.4f residue=%.4f | instr_total=%.4f remainder=%.4f"
    % (
        W_chunk,
        W_step,
        W_decode1,
        W_sync,
        W_residue,
        W_chunk + W_step + W_sync,
        remainder,
    ),
    flush=True,
)
print("P3-FULL-WALLS %s" % [m["full_wall_s"] for m in measures], flush=True)

# the per-run json (the H1 fix: the unique file, no clobber) + the binary
# stamp (the driver's own wheel_stamp)
stamp = BD.wheel_stamp(root)
json.dump(
    {
        "model_id": model_id,
        "load_s": round(load_s, 1),
        "stamp": stamp,
        "measures": measures,
        "region_med3_ms": W_region,
        "pieces_med3_ms": {
            "chunk": W_chunk,
            "step": W_step,
            "decode1": W_decode1,
            "sync": W_sync,
            "residue": W_residue,
        },
        "remainder_ms": round(remainder, 4),
        "pre_walls_ms": [m["region_ms"] for m in measures],
        "full_walls_s": [m["full_wall_s"] for m in measures],
    },
    open(os.path.join(out_dir, run_tag + ".json"), "w"),
    indent=1,
)
print("P3-DONE", flush=True)
