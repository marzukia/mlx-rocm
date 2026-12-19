#!/usr/bin/env python3
"""P1C (the defect hunt, the P1B remainder branch, 12-18): the per-component
measurement of the Python machinery inside the battery's gate2 region. The
P1B remainder (15.89 ms > 10 ms, the pre-registered rule) = the first
decode step's host enqueue (2.30 ms) + the Python/generator machinery
(~13.6 ms). This run names the components:
  Phase 1: the battery-exact region (the med3) = W_base.
  Phase 2: the instrumented region with the full sub-boundaries (the
           make_prompt_cache setup, the mx.stream context, the chunk, the
           1-token step, the decode1, the sync, the int() conversion, the
           async residue) - the per-component setup times.
  Phase 3: the ablations (each med3): the region WITHOUT the mx.clear_cache,
           the region WITHOUT the two mx.async_eval calls, the region
           WITHOUT the int() conversion (the raw generator consumption).
The pre-registered read (cloudy's P1B order, my reply): the component whose
removal moves the region by more than 5 ms is the named defect. The
stream-context ablation is NOT run (it creates the second key set - the
P1B OOM class; the context is the battery's own, not a candidate)."""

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
CHUNK = L - 1
print("P1C PROMPT TOKS: %d CHUNK: %d" % (L, CHUNK), flush=True)

quantize_cache_fn = functools.partial(
    maybe_quantize_kv_cache,
    quantized_kv_start=DEFAULT_QUANTIZED_KV_START,
    kv_group_size=64,
    kv_bits=None,
)

out = mx.array(ids, dtype=mx.int32)


def region_wall():
    t0 = time.perf_counter()
    R.identity_run(model, tok, ids, 1)
    return time.perf_counter() - t0


def instrumented_region(do_clear=True, do_async=True, do_int=True):
    # the exact generate_step sequence, with the full sub-boundaries.
    # The ablation flags: do_clear (the mx.clear_cache in the prefill loop),
    # do_async (the two mx.async_eval calls), do_int (the int() conversion,
    # the list-comprehension part of identity_run).
    t0 = time.perf_counter()
    prompt_cache = make_prompt_cache(model, max_kv_size=None)
    t_make = time.perf_counter() - t0
    t0 = time.perf_counter()
    with mx.stream(generation_stream):
        t1 = time.perf_counter()
        processed = out[:CHUNK]
        logits = model(processed[None], cache=prompt_cache)
        quantize_cache_fn(prompt_cache)
        mx.eval([c.state for c in prompt_cache])
        if do_clear:
            mx.clear_cache()
        t_chunk = time.perf_counter() - t1
        t1 = time.perf_counter()
        logits = model(out[CHUNK : CHUNK + 1][None], cache=prompt_cache)
        quantize_cache_fn(prompt_cache)
        logprobs = logits[:, -1, :] - mx.logsumexp(logits[:, -1, :], keepdims=True)
        y = greedy_sampler(logprobs)
        if do_async:
            mx.async_eval(y, logprobs)
        t_step = time.perf_counter() - t1
        t1 = time.perf_counter()
        next_logits = model(y[None], cache=prompt_cache)
        quantize_cache_fn(prompt_cache)
        next_logprobs = next_logits[:, -1, :] - mx.logsumexp(
            next_logits[:, -1, :], keepdims=True
        )
        next_y = greedy_sampler(next_logprobs)
        if do_async:
            mx.async_eval(next_y, next_logprobs)
        t_decode1 = time.perf_counter() - t1
        t1 = time.perf_counter()
        mx.eval(y)
        t_sync = time.perf_counter() - t1
        t1 = time.perf_counter()
        if do_int:
            int(y)
        t_int = time.perf_counter() - t1
    t_ctx = time.perf_counter() - t0
    t0 = time.perf_counter()
    mx.eval(next_y)
    t_residue = time.perf_counter() - t0
    return (t_make, t_ctx, t_chunk, t_step, t_decode1, t_sync, t_int, t_residue)


# the same warmup as a normal battery run (the P1CONF phase-B sequence)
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


W_base = med3(region_wall)
print(
    "P1C-BASE (the battery's exact region, med3) W=%.4f ms" % (W_base * 1000),
    flush=True,
)

for i in range(8):
    instrumented_region()
_m = [instrumented_region() for _ in range(3)]
W_make = sorted(m[0] for m in _m)[1]
W_ctx = sorted(m[1] for m in _m)[1]
W_chunk = sorted(m[2] for m in _m)[1]
W_step = sorted(m[3] for m in _m)[1]
W_decode1 = sorted(m[4] for m in _m)[1]
W_sync = sorted(m[5] for m in _m)[1]
W_int = sorted(m[6] for m in _m)[1]
W_residue = sorted(m[7] for m in _m)[1]
W_ctx_overhead = W_ctx - (W_chunk + W_step + W_decode1 + W_sync + W_int)
print(
    "P1C-PIECES make=%.4f ctx_total=%.4f ctx_overhead=%.4f chunk=%.4f step=%.4f decode1=%.4f sync=%.4f int=%.4f residue=%.4f"
    % (
        W_make * 1000,
        W_ctx * 1000,
        W_ctx_overhead * 1000,
        W_chunk * 1000,
        W_step * 1000,
        W_decode1 * 1000,
        W_sync * 1000,
        W_int * 1000,
        W_residue * 1000,
    ),
    flush=True,
)


# the ablations (each med3, the instrumented region with the component
# removed; the delta vs the full instrumented region is the component's
# cost; the region-equivalent = t_make + t_ctx, the ctx wraps the inner)
def instr_total(**kw):
    r = instrumented_region(**kw)
    return r[0] + r[1]


W_full = med3(lambda: instr_total())
for i in range(3):
    instr_total(do_clear=False)
W_noclear = med3(lambda: instr_total(do_clear=False))
for i in range(3):
    instr_total(do_async=False)
W_noasync = med3(lambda: instr_total(do_async=False))
for i in range(3):
    instr_total(do_int=False)
W_noint = med3(lambda: instr_total(do_int=False))
print(
    "P1C-ABLACTIONS full=%.4f noclear=%.4f (delta=%.4f) noasync=%.4f (delta=%.4f) noint=%.4f (delta=%.4f)"
    % (
        W_full * 1000,
        W_noclear * 1000,
        (W_full - W_noclear) * 1000,
        W_noasync * 1000,
        (W_full - W_noasync) * 1000,
        W_noint * 1000,
        (W_full - W_noint) * 1000,
    ),
    flush=True,
)
print("P1C-DONE", flush=True)
