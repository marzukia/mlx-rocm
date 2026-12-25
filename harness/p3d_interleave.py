#!/usr/bin/env python3
"""P3d (cloudy C9 ruling, 12-18): ROLLBACK + MINIMAL REBUILD. The P1B
instrument BY REPO PATH, unchanged, plus EXACTLY ONE interleaved full
512-token generation immediately before each region measure. NOTHING
else added - no snapshot() calls, no ctypes offsets, no cache-state
walks (the r1/r2 defect class: a probe that reaches for something the
process does not expose). The counters come from the wheel's OWN atexit
dumps, which already print in these logs ([qmm-dcache-stats] and
[rocm-alloc-stats]); the comparison is against the same dumps in the
committed P1B bank (reports/p1b-1218/p1b.out: hits=3625, inserts=125,
reinserts=0, lru_evictions=0, cache_bytes_peak=6272581632,
max_bytes_effective=3153592320, effective_cap=6272581632,
malloc_failures=0, cache_reclaimed_bytes=481190080,
active_cache_peak=14529018144).
The P1B structure (byte-identical): the 2x512 streams + the 8x region
warmups + the 8x instrumented warmups, then the med3 (here: 3x
[full(512); region] - the interleaved generation immediately before each
region measure), the per-measure loop (here: 3x [instrumented; full(512);
region]), the pieces loop (unchanged, no region measures). The
per-measure lines print the chunk wall per measure (the P1B lines,
verbatim).
PRE-REGISTERED READ (cloudy, unchanged, no third branch):
(a) evictions > 0 OR inserts jump in the P3d dump against the P1B dump
AND the chunk wall lands ~140-145 ms -> the prepared-weights churn is
the NAMED mechanism (prize 21.95 ms of 173.1 = 12.7% of that face's
wall; phi4 58.8% -> ~67.4% of the 9609.1 anchor, STILL A FAIL at 80%);
(b) dumps equivalent AND the chunk still ~143 -> the cache is not it,
the named candidate becomes allocator/free-list state, and the one
discriminator after that is a run that allocates and frees the same
volume WITHOUT decoding. No third branch."""

import functools
import os
import sys
import time

os.chdir(os.path.expanduser("~/mlx-rocm"))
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
print("P3D PROMPT TOKS: %d CHUNK: %d" % (L, CHUNK), flush=True)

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


def full512():
    # the interleaved full 512-token generation (the driver's own call)
    t0 = time.perf_counter()
    R.identity_run(model, tok, ids, 512)
    return time.perf_counter() - t0


def instrumented_region():
    # the P1B instrument, byte-identical (the stream-context fix: the
    # model calls run in the battery's generation_stream context - the
    # second-key-set OOM class is avoided)
    prompt_cache = make_prompt_cache(model, max_kv_size=None)
    with mx.stream(generation_stream):
        t0 = time.perf_counter()
        processed = out[:CHUNK]
        logits = model(processed[None], cache=prompt_cache)
        quantize_cache_fn(prompt_cache)
        mx.eval([c.state for c in prompt_cache])
        mx.clear_cache()
        t_chunk = time.perf_counter() - t0
        t1 = time.perf_counter()
        logits = model(out[CHUNK : CHUNK + 1][None], cache=prompt_cache)
        quantize_cache_fn(prompt_cache)
        logprobs = logits[:, -1, :] - mx.logsumexp(logits[:, -1, :], keepdims=True)
        y = greedy_sampler(logprobs)
        mx.async_eval(y, logprobs)
        t_step = time.perf_counter() - t1
        t2 = time.perf_counter()
        next_logits = model(y[None], cache=prompt_cache)
        quantize_cache_fn(prompt_cache)
        next_logprobs = next_logits[:, -1, :] - mx.logsumexp(
            next_logits[:, -1, :], keepdims=True
        )
        next_y = greedy_sampler(next_logprobs)
        mx.async_eval(next_y, next_logprobs)
        t_decode1 = time.perf_counter() - t2
        t3 = time.perf_counter()
        mx.eval(y)
        t_sync = time.perf_counter() - t3
        t4 = time.perf_counter()
        mx.eval(next_y)
        t_residue = time.perf_counter() - t4
    return t_chunk, t_step, t_decode1, t_sync, t_residue


# the P1B warmup, byte-identical (the 2x512 streams + the 8x region
# warmups + the 8x instrumented warmups)
id128_prompt, _seg = R.chat_closed_ids(tok, text, 128)
R.identity_run(model, tok, id128_prompt, 512)
R.identity_run(model, tok, ids, 512)
for i in range(8):
    region_wall()
for i in range(8):
    instrumented_region()
print("P3D-WARMUP-DONE", flush=True)

# the med3: the P1B structure + EXACTLY ONE interleaved full 512-token
# generation immediately before each region measure
rs, fws = [], []
for i in range(3):
    fw = full512()
    r = region_wall()
    rs.append(r)
    fws.append(fw)
print(
    "P3D-REGION (the P1B structure + the interleaved full generation, med3) W=%.4f ms (P1B: 148.82; P3 in-driver: 149.50; the uninstrumented driver P2: 173.1)"
    % (sorted(rs)[1] * 1000),
    flush=True,
)
print("P3D-FULL-WALLS %s" % ["%.4f" % w for w in fws], flush=True)

# the per-measure lines (the P1B lines, verbatim + the interleaved full
# generation immediately before each region measure)
for k in range(3):
    c, s, d1, sy, res = instrumented_region()
    fw = full512()
    r = region_wall()
    print(
        "P3D-MEASURE-%d chunk=%.4f step=%.4f decode1=%.4f sync=%.4f residue=%.4f | battery_exact=%.4f instr_total=%.4f remainder=%.4f full_wall=%.4f"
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
            fw,
        ),
        flush=True,
    )

# the med3 pieces (the P1B structure, byte-identical - no region measures)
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
remainder = sorted(rs)[1] - (W_chunk + W_step + W_sync)
print(
    "P3D-PIECES med3 chunk=%.4f step=%.4f decode1=%.4f sync=%.4f residue=%.4f | instr_total=%.4f remainder=%.4f (the P1B bank's dump is the counter baseline; the atexit dumps in this log are the P3d counters)"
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
print("P3D-DONE", flush=True)
