#!/usr/bin/env python3
"""P3e (cloudy C9 branch-(b) discriminator, 12-18): take P3d exactly as
it is and REPLACE the interleaved 512-token generation with an
allocation+free of the same volume and the same shape classes the
generation touched (the KV + intermediate tensors, no model call, no
decoding). Everything else byte-identical to P3d (the P1B instrument,
by repo path, unchanged; the 2x512 streams + the 8x region warmups +
the 8x instrumented warmups; the med3 + the per-measure loop + the
pieces loop; the wheel's atexit dumps are the counters, the P1B bank's
dump the baseline).
The replacement (the same volume + shape classes the 512-token
generation touched, no model call, no decoding): the 32-layer KV state
(the keys/values [1, 512, 8, 128] bf16 - the 67.1 MB class the
generation retained; the generation's actual KV is the quantized class
- the bf16 volume is the upper bound, stated) + the per-step
intermediate class (the logits [1, 151936] bf16 + the attention output
[1, 1, 24, 128] bf16, allocated + freed per step - the generation's
cadence). Each allocation is eval'd (the GPU buffer is really
allocated + zero-filled) and the del drops the refcount (the allocator's
free path - the reclaim class under test).
PRE-REGISTERED READ (cloudy, no third branch):
(a) the region lands ~173 -> the allocator reclaim/free-list path is
the NAMED mechanism inside our timed region, the fix is structural
(pre-size the pool / stop reclaim inside the timed region), prize
23.84 ms = 13.7% of that face's wall;
(b) the region lands ~149-151 -> the allocator is not it either; then
the remaining candidate is the generator/queue teardown and the
discriminator is a volume ladder (interleave 64 / 256 / 512-token
generations and report whether the remainder scales with prior volume)
- bring that design before running it."""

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
print("P3E PROMPT TOKS: %d CHUNK: %d" % (L, CHUNK), flush=True)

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


def alloc_free_like_generation():
    # the allocation+free of the same volume + the same shape classes
    # the 512-token generation touched (no model call, no decoding):
    # the 32-layer KV state (the 67.1 MB bf16 class - the upper bound
    # of the generation's quantized KV, stated) + the per-step
    # intermediate class (the logits + the attention output, the
    # generation's alloc/free cadence)
    t0 = time.perf_counter()
    kv = [mx.zeros((1, 512, 8, 128), dtype=mx.bfloat16) for _ in range(64)]
    mx.eval(*kv)  # the KV block allocated + zero-filled (the 67.1 MB class)
    for _ in range(512):
        lg = mx.zeros((1, 151936), dtype=mx.bfloat16)
        ao = mx.zeros((1, 1, 24, 128), dtype=mx.bfloat16)
        mx.eval(lg, ao)  # the per-step intermediate class allocated
        del lg, ao  # freed (the allocator's free path - the reclaim class)
    del kv  # the KV block freed (the generation's end-of-run free)
    mx.eval()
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
print("P3E-WARMUP-DONE", flush=True)

# the med3: the P3d structure + the interleaved alloc/free (the 512-token
# generation replaced)
rs, aws = [], []
for i in range(3):
    aw = alloc_free_like_generation()
    r = region_wall()
    rs.append(r)
    aws.append(aw)
print(
    "P3E-REGION (the P3d structure + the interleaved alloc/free, med3) W=%.4f ms (P1B: 148.82; P3d interleaved: 173.57; the uninstrumented driver P2: 173.1)"
    % (sorted(rs)[1] * 1000),
    flush=True,
)
print("P3E-ALLOCFREE-WALLS %s" % ["%.4f" % w for w in aws], flush=True)

# the per-measure lines (the P3d lines, verbatim + the interleaved
# alloc/free replacing the full generation)
for k in range(3):
    c, s, d1, sy, res = instrumented_region()
    aw = alloc_free_like_generation()
    r = region_wall()
    print(
        "P3E-MEASURE-%d chunk=%.4f step=%.4f decode1=%.4f sync=%.4f residue=%.4f | battery_exact=%.4f instr_total=%.4f remainder=%.4f allocfree_wall=%.4f"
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
            aw,
        ),
        flush=True,
    )

# the med3 pieces (the P3d structure, byte-identical - no region measures)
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
    "P3E-PIECES med3 chunk=%.4f step=%.4f decode1=%.4f sync=%.4f residue=%.4f | instr_total=%.4f remainder=%.4f (the P1B bank's dump is the counter baseline; the atexit dumps in this log are the P3e counters)"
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
print("P3E-DONE", flush=True)
