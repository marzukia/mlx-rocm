#!/usr/bin/env python3
"""P1B (cloudy P0 acceptance, 12-18): instrument the BATTERY'S OWN gate2
region from the inside, one process, the same build (db23de31, the c2b
venv), the same warmup as a normal battery run (the gate1 2x512 identity
runs + the 8 warmups - the P1CONF phase-B sequence), printed per measure
into the run's own log (C15). The 173.8 ms decomposed piece by piece:
  t_chunk    = the 977-token prefill chunk (the prefill loop, one
               iteration, generate.py:434-449: the _model_call + the
               quantize_cache_fn + the mx.eval of the cache states + the
               mx.clear_cache)
  t_step     = the 1-token step (the 978th token, generate.py:451: the
               _step = the 1-token _model_call + the quantize_cache_fn +
               the logsumexp + the greedy argmax + the mx.async_eval)
  t_decode1  = the first decode step (the n=0 next_y, generate.py:455-457,
               enqueued, the mx.async_eval in flight at the region end)
  t_sync     = the first token's sync (the mx.eval(y), generate.py:461-462)
  t_residue  = the async-eval residue (the explicit drain of the pending
               decode 1 after the region)
The battery-exact region (identity_run(..., 1), the run.py:463-468
pattern) is the cross-check: the instrumented total (chunk + step +
decode1 + sync) must reproduce it (the same op sequence). The
unexplained remainder = the battery-exact region - (chunk + step + sync);
the decode 1 is enqueued, not synced, in the region.
The pre-registered rule (cloudy, written now): if the battery's internal
decomposition leaves an UNEXPLAINED remainder above 10 ms, that remainder
becomes the top software target (bigger than any attention shave, a defect
in our own path). If it accounts for the wall completely (<= 10 ms), the
corrected ~160 ms is the truth, the milestone needs 1.243x from attention,
and the named surface is the value-staging phase (30.52%). No third
interpretation."""

import functools
import os
import sys
import time

os.chdir("$HOME/mlx-rocm")
sys.path.insert(0, "harness")
import mlx.core as mx
import run as R
from mlx_lm.generate import (
    DEFAULT_QUANTIZED_KV_START,
    generate_step,
    generation_stream,
    greedy_sampler,
    make_prompt_cache,
    maybe_quantize_kv_cache,
)

model_src = "models/Phi-4-mini-instruct-q8full"
model, tok, md = R.load_engine(model_src)
text = open("harness/battery/identity_prompt.txt").read()
ids = R.encode(tok, text, chat=True)
L = len(ids)
CHUNK = L - 1  # the 977-token chunk (the total-1 rule, generate.py:434)
print("P1B PROMPT TOKS: %d CHUNK: %d" % (L, CHUNK), flush=True)

quantize_cache_fn = functools.partial(
    maybe_quantize_kv_cache,
    quantized_kv_start=DEFAULT_QUANTIZED_KV_START,
    kv_group_size=64,
    kv_bits=None,
)

out = mx.array(ids, dtype=mx.int32)


def region_wall():
    # the battery's exact timed region (run.py:463-468)
    t0 = time.perf_counter()
    R.identity_run(model, tok, ids, 1)
    return time.perf_counter() - t0


def instrumented_region():
    # the exact generate_step sequence, with the sub-boundaries measured.
    # The model calls run in the SAME stream context as the battery
    # (generate.py:396 the 'with mx.stream(stream)' wrap; the
    # generation_stream is the thread-local stream, NOT the default -
    # the dequant-cache key carries the construction-time stream index,
    # so a manual call outside the context creates a second key set
    # (the P1B attempt-2 OOM class: 250 inserts, the 12.5 GB cache
    # bytes, the 16.5 GB allocator peak)).
    prompt_cache = make_prompt_cache(model, max_kv_size=None)
    with mx.stream(generation_stream):
        t0 = time.perf_counter()
        # the prefill loop (one iteration: the 977-token chunk)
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


# the same warmup as a normal battery run (the gate1 2x512 identity runs +
# the 8 warmups - the P1CONF phase-B sequence), THEN the instrumented warm
# (the dequant cache is in its steady state after the battery-exact warmup:
# the working set fits the 8 GiB cap, the churn class is avoided - the
# first attempt interleaved the 16 prefill-equivalents and OOM'd at the
# 16.5 GB allocator peak)
id128_prompt, _seg = R.chat_closed_ids(tok, text, 128)
R.identity_run(model, tok, id128_prompt, 512)
R.identity_run(model, tok, ids, 512)
for i in range(8):
    region_wall()
for i in range(8):
    instrumented_region()


def med3(fn):
    ts = [fn() for _ in range(3)]
    return sorted(ts)[1]


W_region = med3(region_wall)
print(
    "P1B-REGION (the battery's exact timed region, med3) W=%.4f ms" % (W_region * 1000),
    flush=True,
)

# the per-measure lines (C15): all five pieces + the battery-exact cross-check
for k in range(3):
    c, s, d1, sy, res = instrumented_region()
    r = region_wall()
    print(
        "P1B-MEASURE-%d chunk=%.4f step=%.4f decode1=%.4f sync=%.4f residue=%.4f | battery_exact=%.4f instr_total=%.4f remainder=%.4f"
        % (
            k,
            c * 1000,
            s * 1000,
            d1 * 1000,
            sy * 1000,
            res * 1000,
            r * 1000,
            (c + s + sy) * 1000,
            r * 1000 - (c + s + sy) * 1000,
        ),
        flush=True,
    )

# the med3 pieces (each piece separately, the instrumented calls)
_c, _s, _d1, _sy, _res = [], [], [], [], []
for _ in range(3):
    c, s, d1, sy, res = instrumented_region()
    _c.append(c)
    _s.append(s)
    _d1.append(d1)
    _sy.append(sy)
    _res.append(res)
W_chunk = sorted(_c)[1]
W_step = sorted(_s)[1]
W_decode1 = sorted(_d1)[1]
W_sync = sorted(_sy)[1]
W_residue = sorted(_res)[1]
remainder = W_region - (W_chunk + W_step + W_sync)
print(
    "P1B-PIECES med3 chunk=%.4f step=%.4f decode1=%.4f sync=%.4f residue=%.4f | instr_total=%.4f remainder=%.4f (the pre-registered rule: >10 ms = the top software target; <=10 ms = the corrected ~160 ms is the truth)"
    % (
        W_chunk * 1000,
        W_step * 1000,
        W_decode1 * 1000,
        W_sync * 1000,
        W_residue * 1000,
        (W_chunk + W_step + W_sync) * 1000,
        remainder * 1000,
    ),
    flush=True,
)
print("P1B-DONE", flush=True)
