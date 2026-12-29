#!/usr/bin/env python3
"""P3f (cloudy, 12-18): the volume-ladder discriminator for the
post-decode region state (the P3d +24.75 ms class). P3e (the no-decode
alloc/free test) fired branch (b): the allocator/free-list path is DEAD
(cloudy's own named candidate, killed by his own pre-registered test -
recorded as his finding dying, not a neutral result). What survives is
the difference between a real generation and an allocate-and-free: the
generation is the only thing that runs DECODE-SHAPED work (per-step
GEMMs at N=1) and leaves the generator's queue/graph state behind.
CLOUDY'S HYPOTHESIS (his naming, his to prove or drop): the
[gemm-decide] lines show the library choosing an algorithm per shape
with a workspace request; a decode-shaped step touches GEMM shapes the
prefill never uses; if that changes the plan/algo state the next
prefill reads, the cost lands inside the region on work the piece
timers don't cover. Prediction that separates it from teardown: it
should show up with as little as ONE decode step, and NOT scale with
generation length.
DESIGN (cloudy's two mandatory changes, both controls, not extras):
1. the ladder extends DOWN: N = 1, 8, 64, 256, 512 (not starting at 64)
- if the effect appears at N=1, "prior-work volume" is dead on the spot
and the decode-shape-state class is the named mechanism;
2. the ladder runs FORWARD AND REVERSE in the same process
(1,8,64,256,512 then 512,256,64,8,1), med3 per arm, the per-arm wall
AND the remainder reported for both passes - tonight's own data has a
measured monotone ramp inside one session (a face climbing
3254 -> 3364 -> 3389 with repetition), so a trend that tracks position
in the run is NOT a volume effect; a volume mechanism must survive the
reversal, a mechanism that only appears in the forward pass is
position/state drift (stated plainly).
PROTOCOL: P3d as-is (the P1B instrument by repo path, unchanged; the
2x512 streams + the 8x region warmups + the 8x instrumented warmups,
byte-identical), then per arm 3x [instrumented_region(); full(N);
region_wall()] - the P3d per-measure line with N variable (the
remainder = region_wall - (chunk + step + sync), the P3d-class
quantity, comparable to the P1B 16.3 class and the P3d 39.7 class).
full(N) = the driver's own R.identity_run(model, tok, ids, N) call
(the real generation, wall-timed). One result file per arm
(/tmp/p3f/<pass>_N<n>.json): the per-measure values + the med3 of the
full wall, the region wall and the remainder, + the pieces med3.
PRE-REGISTERED READ (cloudy, no third branch):
(a) the remainder scales monotonically with N in BOTH passes -> the
mechanism is prior-work volume (the generator queue/teardown grows
with the work done), fix = drain/teardown outside the timed region;
(b) the remainder jumps to the P3d level at N=1 and stays flat -> the
mechanism is the decode-shaped GEMM/plan state, and the next
discriminator is a run that calls the decode GEMM directly without a
generation. No "state" as an answer, no machine framing."""

import functools
import json
import os
import sys
import time

os.chdir(os.path.expanduser("~/mlx-rocm"))
sys.path.insert(0, "harness")
import mlx.core as mx
import run as R
from mlx_lm.generate import (
    DEFAULT_QUANTIZED_KV_START,
    generation_stream,
    greedy_sampler,
    make_prompt_cache,
    maybe_quantize_kv_cache,
)

model_src = "models/Phi-4-mini-instruct-q8full"
model, tok, md = R.load_engine(model_src)
text = open("harness/battery/identity_prompt.txt").read()  # noqa: SIM115
ids = R.encode(tok, text, chat=True)
L = len(ids)
CHUNK = L - 1  # the 977-token chunk (the total-1 rule, generate.py:434)
print("P3F PROMPT TOKS: %d CHUNK: %d" % (L, CHUNK), flush=True)  # noqa: UP031

quantize_cache_fn = functools.partial(
    maybe_quantize_kv_cache,
    quantized_kv_start=DEFAULT_QUANTIZED_KV_START,
    kv_group_size=64,
    kv_bits=None,
)

out = mx.array(ids, dtype=mx.int32)


def region_wall():
    # the battery's exact timed region (run.py:463-468), byte-identical
    t0 = time.perf_counter()
    R.identity_run(model, tok, ids, 1)
    return time.perf_counter() - t0


def full_n(n):
    # the interleaved full N-token generation (the driver's own call),
    # wall-timed - the real generation, not the alloc/free substitute
    t0 = time.perf_counter()
    R.identity_run(model, tok, ids, n)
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
print("P3F-WARMUP-DONE", flush=True)

ARMS = [1, 8, 64, 256, 512]


def med3(xs):
    return sorted(xs)[1]


def run_pass(passname, order):
    for n in order:
        fs, rs, rems, pieces = [], [], [], []
        for i in range(3):
            c, s, d1, sy, res = instrumented_region()
            fw = full_n(n)
            r = region_wall()
            fs.append(fw)
            rs.append(r)
            rems.append(r - (c + s + sy))  # the P3d-class remainder
            pieces.append((c, s, d1, sy, res))
        record = {
            "pass": passname,
            "N": n,
            "full_walls_s": [round(x, 6) for x in fs],
            "region_ms": [round(x * 1000, 4) for x in rs],
            "remainder_ms": [round(x * 1000, 4) for x in rems],
            "med3": {
                "full_wall_s": round(med3(fs), 6),
                "region_ms": round(med3(rs) * 1000, 4),
                "remainder_ms": round(med3(rems) * 1000, 4),
            },
            "pieces_med3_ms": {
                k: round(med3(v) * 1000, 4)
                for k, v in zip(
                    ("chunk", "step", "decode1", "sync", "residue"),
                    zip(*pieces),
                )
            },
        }
        path = "/tmp/p3f/%s_N%d.json" % (passname, n)  # noqa: UP031
        with open(path, "w") as f:
            json.dump(record, f, indent=1)
        print(
            "P3F-ARM %s N=%d full_wall_med3=%.4f s region_med3=%.4f ms remainder_med3=%.4f ms file=%s"  # noqa: UP031
            % (passname, n, med3(fs), med3(rs) * 1000, med3(rems) * 1000, path),
            flush=True,
        )
        print(
            "P3F-ARM-MEASURES %s N=%d full=%s region=%s rem=%s"  # noqa: UP031
            % (
                passname,
                n,
                [f"{x:.4f}" for x in fs],
                ["%.4f" % (x * 1000) for x in rs],
                ["%.4f" % (x * 1000) for x in rems],
            ),
            flush=True,
        )


run_pass("fwd", ARMS)
run_pass("rev", list(reversed(ARMS)))
print("P3F-DONE", flush=True)
