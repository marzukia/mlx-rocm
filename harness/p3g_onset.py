#!/usr/bin/env python3
"""P3g (cloudy 12-18, the onset-resolution + the device-wide-wait
discriminator, 1 run, ~2-3 min): arms N = 2, 4, 8 (the onset
resolution: P3f showed the cost arrives fast - 1 to 8 steps = +14.5 ms
- and saturates; N=2/4 resolve where it turns on), EACH in two
variants: (i) exactly as P3f (the P3f per-measure protocol, byte-
identical: 3x [instrumented_region(); full(N); region_wall()]),
(ii) the same with a DEVICE-WIDE WAIT between the prior work and the
region measure - not a stream-scoped eval; the wait call is named in
the log (the mx.synchronize() class: the wheel's top-level device
sync, which waits for in-flight work on the device, in contrast to
the P3b drain = the stream-scoped mx.eval() on the generation stream,
which only waits for work enqueued on that stream). med3 per arm per
variant; one result file per arm (6 files: <variant>_N<n>.json);
ONE OUTPUT DIRECTORY PER ATTEMPT (the clobber finding: the r1 crash
log was overwritten by r2 reusing /tmp/p3c - the launcher's OUT is
per-attempt). THE AUDIT'S FREE ADDITION: the per-measure memory
probes (mx.get_active_memory / mx.get_peak_memory /
mx.get_cache_memory - the allocator state per measure) + the
[gemm-decide] line count per measure (the markers P3G-MEASURE-START/
END in the log, the launcher's post-run count between the markers) +
the wheel's OWN atexit dumps ([qmm-dcache-stats] + [rocm-alloc-
stats]) as the counters, the P1B bank's dump the baseline (the
dcache/alloc atexit dumps are the only in-process counters the wheel
exposes - the per-measure dcache/alloc counters are the memory
probes, stated). PRE-REGISTERED READ (cloudy, no third branch):
(a) the device-wide wait returns the region to baseline (~149-152)
at EVERY N -> the cost is QUEUED work after all, P3b's drain was
vacuous, the graded prefill number is contaminated by prior decode
work, the fix is a correct drain in the harness, and the
consequence is the 7-face board re-measured on the fixed protocol
with BOTH numbers to the operator;
(b) the wait does NOT restore baseline -> the cost is state carried
across calls, and the next discriminator is a fresh-model-instance
arm in the same process (clean instance = the state is per-instance)
- that design comes before it runs. No "state" as an answer, no
machine framing."""

import functools
import json
import os
import sys
import time

os.chdir(os.environ.get("P3G_CWD", os.path.expanduser("~/mlx-rocm")))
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
print("P3G PROMPT TOKS: %d CHUNK: %d" % (L, CHUNK), flush=True)  # noqa: UP031

quantize_cache_fn = functools.partial(
    maybe_quantize_kv_cache,
    quantized_kv_start=DEFAULT_QUANTIZED_KV_START,
    kv_group_size=64,
    kv_bits=None,
)

out = mx.array(ids, dtype=mx.int32)


# the device-wide wait (the named call: the wheel's top-level device
# sync - it waits for in-flight work on the device, in contrast to
# the P3b drain = the stream-scoped mx.eval() on the generation
# stream, which only waits for work enqueued on that stream)
def device_wait():
    t0 = time.perf_counter()
    mx.synchronize()
    return time.perf_counter() - t0


def mem_probe():
    # the allocator state per measure (the audit's free addition; the
    # top-level, non-deprecated getters)
    return (mx.get_active_memory(), mx.get_peak_memory(), mx.get_cache_memory())


def region_wall():
    # the battery's exact timed region (run.py:463-468), byte-identical
    t0 = time.perf_counter()
    R.identity_run(model, tok, ids, 1)
    return time.perf_counter() - t0


def full_n(n):
    # the interleaved full N-token generation (the driver's own call),
    # wall-timed - the real generation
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
print("P3G-WARMUP-DONE", flush=True)
print(
    "P3G-WAIT-CALL mx.synchronize() (the wheel's top-level device sync - it waits for in-flight work on the device, in contrast to the P3b drain = the stream-scoped mx.eval() on the generation stream, which only waits for work enqueued on that stream)",
    flush=True,
)

OUTDIR = os.environ.get("P3G_OUT", "/tmp/p3g_a1")
ARMS = [2, 4, 8]


def med3(xs):
    return sorted(xs)[1]


def run_variant(variant, n):
    fs, rs, rems, waits, mems, pieces = [], [], [], [], [], []
    for i in range(3):
        print("P3G-MEASURE-START %s N=%d i=%d" % (variant, n, i), flush=True)  # noqa: UP031
        c, s, d1, sy, res = instrumented_region()
        fw = full_n(n)
        w = device_wait() if variant == "wait" else 0.0
        r = region_wall()
        act, pk, ch = mem_probe()
        fs.append(fw)
        rs.append(r)
        rems.append(r - (c + s + sy))  # the P3f-class remainder
        waits.append(w)
        mems.append((act, pk, ch))
        pieces.append((c, s, d1, sy, res))
        print(
            "P3G-MEASURE-END %s N=%d i=%d active_gb=%.3f peak_gb=%.3f cache_gb=%.3f wait_wall_s=%.5f"  # noqa: UP031
            % (variant, n, i, act / 1e9, pk / 1e9, ch / 1e9, w),
            flush=True,
        )
    record = {
        "variant": variant,
        "N": n,
        "full_walls_s": [round(x, 6) for x in fs],
        "region_ms": [round(x * 1000, 4) for x in rs],
        "remainder_ms": [round(x * 1000, 4) for x in rems],
        "wait_walls_s": [round(x, 6) for x in waits],
        "mem_gb": {
            "active": [round(x[0] / 1e9, 3) for x in mems],
            "peak": [round(x[1] / 1e9, 3) for x in mems],
            "cache": [round(x[2] / 1e9, 3) for x in mems],
        },
        "med3": {
            "full_wall_s": round(med3(fs), 6),
            "region_ms": round(med3(rs) * 1000, 4),
            "remainder_ms": round(med3(rems) * 1000, 4),
            "wait_wall_s": round(med3(waits), 6),
        },
        "pieces_med3_ms": {
            k: round(med3(v) * 1000, 4)
            for k, v in zip(
                ("chunk", "step", "decode1", "sync", "residue"),
                zip(*pieces),
            )
        },
    }
    path = os.path.join(OUTDIR, "%s_N%d.json" % (variant, n))  # noqa: UP031
    with open(path, "w") as f:
        json.dump(record, f, indent=1)
    print(
        "P3G-ARM %s N=%d full_wall_med3=%.4f s region_med3=%.4f ms remainder_med3=%.4f ms wait_med3=%.5f s file=%s"  # noqa: UP031
        % (variant, n, med3(fs), med3(rs) * 1000, med3(rems) * 1000, med3(waits), path),
        flush=True,
    )
    print(
        "P3G-ARM-MEASURES %s N=%d full=%s region=%s rem=%s"  # noqa: UP031
        % (
            variant,
            n,
            [f"{x:.4f}" for x in fs],
            ["%.4f" % (x * 1000) for x in rs],
            ["%.4f" % (x * 1000) for x in rems],
        ),
        flush=True,
    )


for n in ARMS:
    run_variant("plain", n)  # (i) exactly as P3f
    run_variant("wait", n)  # (ii) + the device-wide wait
print("P3G-DONE", flush=True)
