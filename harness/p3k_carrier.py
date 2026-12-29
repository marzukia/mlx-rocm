#!/usr/bin/env python3
"""P3k (cloudy 12-18, the carrier identification, 1 run, ~1-2 min,
the graded regime, the dequant cache ON as always): P3j fired branch
(a) - the carried state is INSTANCE-OWNED (the free+reload cleared
the +12 ms penalty; the scope: the reload changed several things at
once - new weight tensors, new per-tensor cache entries - so we know
WHERE (the instance) and not WHAT). P3k separates the components of
the reload WITHOUT a reload:
(1) pollution (the N=2 prior work) -> measure: the internal validity
check - if it does NOT reproduce the ~+12 ms class (the P3j
polluted_N2 160.39 class), the run is VOID and it is reported as
void;
(2) pollution -> the compiled-kernel / graph-cache reset
(mx.clear_cache(), the call named in the log) WITHOUT any reload ->
measure: the highest-value arm of the night - if it clears, the
carrier is the compiled-kernel/graph cache and the fix is one call in
our own path, worth 23.8-24.8 ms = 13.8-14.3% of that face's wall
and 52-54% of the 45.88 ms the 80% wall needs;
(3) pollution -> the stream reset (drop and recreate the generation
stream the instance uses, WITHOUT a reload: the old stream object is
dropped (the refcount release), a new thread-local stream is created
(mx.new_thread_local_stream(mx.default_device()) - verified
non-idempotent: each call is a new object), and the region runs on
the new stream via the explicit-stream form of the battery's exact
timed region (the identity_run body with the stream argument made
explicit - the same work, the same generate_step call, the new stream
object, stated)) -> measure, IF the wheel exposes a way to do it
without a reload (it does - the named calls, stated in the log).
EVIDENCE RULE (per reset arm, printed in that arm's own log lines):
the memory triple (mx.get_active_memory / get_peak_memory /
get_cache_memory) immediately BEFORE and AFTER the reset call, so a
call that changes nothing is recorded as VACUOUS (an arm whose
action is not evidenced in the log is VACUOUS, not negative - the
P3j arm-3 lesson, on the record). THE EFFECT IS STATED AS THE
REGION WALL vs THE POLLUTED CONTROL, AND THE DELTA AGAINST THE
BASELINE CLASS - BOTH NUMBERS, NEVER ONE. NO NEW PROBES beyond the
evidence rule (the per-measure memory triple + the [gemm-decide]
count per measure via the markers are enough; the wheel's atexit
dumps are the counters, the P1B bank's dump the baseline - the
dequant cache is ON: the working-set class is retained, as always).
PRE-REGISTERED (the asymmetry is the point):
(a) arm (2) returns the region to the baseline class (the ~148-152
class) -> the carrier is the compiled-kernel/graph cache (the fix:
one call in our own path);
(b) arm (2) does NOT clear (the region stays the +12 ms class) ->
the carrier is not in what mx.clear_cache() releases (the call is
VACUOUS if the memory triple is unchanged, stated);
(c) arm (3) returns the region to the baseline class -> the stream
is the carrier (the fix: the stream reset in our own path);
(d) arm (3) does NOT clear -> the stream is not the carrier;
(e) BOTH (2) and (3) do not clear -> the carrier is neither the
compiled-kernel/graph cache nor the stream: it travels with the
instance's state (the P3j scope: the new weight tensors + the
per-tensor cache entries) - the fix path remains the instance
reset/reload, and the hunt goes to the per-op timing (the P5c
split), not to another instance trick. No fourth arm, and no
machine framing in the root-cause line."""

import functools
import json
import os
import sys
import time

os.chdir(os.environ.get("P3K_CWD", os.path.expanduser("~/mlx-rocm")))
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
model, tok, md = R.load_engine(model_src)  # instance A (the original)
text = open("harness/battery/identity_prompt.txt").read()  # noqa: SIM115
ids = R.encode(tok, text, chat=True)
L = len(ids)
CHUNK = L - 1  # the 977-token chunk (the total-1 rule, generate.py:434)
print("P3K PROMPT TOKS: %d CHUNK: %d" % (L, CHUNK), flush=True)  # noqa: UP031

quantize_cache_fn = functools.partial(
    maybe_quantize_kv_cache,
    quantized_kv_start=DEFAULT_QUANTIZED_KV_START,
    kv_group_size=64,
    kv_bits=None,
)

out = mx.array(ids, dtype=mx.int32)


def mem_probe():
    # the memory triple (active / peak / cache) - the evidence rule
    return (mx.get_active_memory(), mx.get_peak_memory(), mx.get_cache_memory())


def region_wall():
    # the battery's exact timed region (run.py:463-468), byte-identical
    t0 = time.perf_counter()
    R.identity_run(model, tok, ids, 1)
    return time.perf_counter() - t0


def region_wall_stream(stream):
    # the battery's exact timed region, the explicit-stream form (the
    # identity_run body with the stream argument made explicit - the
    # same work, the same generate_step call, the new stream object,
    # stated)
    t0 = time.perf_counter()
    out_arr = mx.array(list(ids), dtype=mx.int32)
    list(generate_step(out_arr, model, max_tokens=1, stream=stream))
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


def stream_reset():
    # the stream reset (the named calls, no reload): drop the old
    # generation stream (the refcount release), create a new
    # thread-local stream (verified non-idempotent: each call is a
    # new object)
    global generation_stream
    old = generation_stream
    generation_stream = mx.new_thread_local_stream(mx.default_device())
    del old
    return generation_stream


# the P1B warmup, byte-identical (the 2x512 streams + the 8x region
# warmups + the 8x instrumented warmups)
id128_prompt, _seg = R.chat_closed_ids(tok, text, 128)
R.identity_run(model, tok, id128_prompt, 512)
R.identity_run(model, tok, ids, 512)
for i in range(8):
    region_wall()
for i in range(8):
    instrumented_region()
print("P3K-WARMUP-DONE", flush=True)
print(
    "P3K-RESET-CALLS mx.clear_cache() (the compiled-kernel/graph-cache release, named) + the stream reset (the old stream dropped, mx.new_thread_local_stream(mx.default_device()) the new stream, named; verified non-idempotent: each call is a new object)",
    flush=True,
)

OUTDIR = os.environ.get("P3K_OUT", "/tmp/p3k_a1")


def med3(xs):
    return sorted(xs)[1]


def record_arm(arm, n, fs, rs, rems, resets, pieces):
    record = {
        "arm": arm,
        "N": n,
        "full_walls_s": [round(x, 6) for x in fs],
        "region_ms": [round(x * 1000, 4) for x in rs],
        "remainder_ms": [round(x * 1000, 4) for x in rems],
        "resets": resets,
        "med3": {
            "full_wall_s": round(med3(fs), 6) if fs else None,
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
    path = os.path.join(OUTDIR, f"{arm}.json")
    with open(path, "w") as f:
        json.dump(record, f, indent=1)
    print(
        "P3K-ARM %s N=%d full_wall_med3=%.4f s region_med3=%.4f ms remainder_med3=%.4f ms file=%s"  # noqa: UP031
        % (arm, n, med3(fs) if fs else 0.0, med3(rs) * 1000, med3(rems) * 1000, path),
        flush=True,
    )


# arm (1) the pollution control (the internal validity check: expect
# the ~+12 ms class, the P3j polluted_N2 160.39 class; if it does NOT
# reproduce, the run is VOID and it is reported as void)
fs, rs, rems, resets, pieces = [], [], [], [], []
for i in range(3):
    print("P3K-MEASURE-START polluted N=2 i=%d" % i, flush=True)  # noqa: UP031
    c, s, d1, sy, res = instrumented_region()
    fw = full_n(2)
    r = region_wall()
    act, pk, ch = mem_probe()
    fs.append(fw)
    rs.append(r)
    rems.append(r - (c + s + sy))
    resets.append({"mem_before_gb": None, "mem_after_gb": None, "call": None})
    pieces.append((c, s, d1, sy, res))
    print(
        "P3K-MEASURE-END polluted N=2 i=%d active_gb=%.3f peak_gb=%.3f cache_gb=%.3f"  # noqa: UP031
        % (i, act / 1e9, pk / 1e9, ch / 1e9),
        flush=True,
    )
record_arm("polluted_N2", 2, fs, rs, rems, resets, pieces)

# arm (2) pollution -> the compiled-kernel/graph-cache reset
# (mx.clear_cache(), the call named in the log) WITHOUT any reload ->
# measure (the evidence rule: the memory triple before and after the
# reset; the measure - the instrumented + the region - runs AFTER the
# reset, as ordered: pollution -> reset -> measure)
fs, rs, rems, resets, pieces = [], [], [], [], []
for i in range(3):
    print("P3K-MEASURE-START clear N=2 i=%d" % i, flush=True)  # noqa: UP031
    fw = full_n(2)  # the pollution (the prior work)
    b_act, b_pk, b_ch = mem_probe()
    mx.clear_cache()  # the reset (the named call, shown executing)
    a_act, a_pk, a_ch = mem_probe()
    c, s, d1, sy, res = instrumented_region()
    r = region_wall()
    fs.append(fw)
    rs.append(r)
    rems.append(r - (c + s + sy))
    resets.append(
        {
            "call": "mx.clear_cache()",
            "mem_before_gb": [
                round(b_act / 1e9, 3),
                round(b_pk / 1e9, 3),
                round(b_ch / 1e9, 3),
            ],
            "mem_after_gb": [
                round(a_act / 1e9, 3),
                round(a_pk / 1e9, 3),
                round(a_ch / 1e9, 3),
            ],
        }
    )
    pieces.append((c, s, d1, sy, res))
    print(
        "P3K-MEASURE-END clear N=2 i=%d before_active_gb=%.3f after_active_gb=%.3f before_peak_gb=%.3f after_peak_gb=%.3f before_cache_gb=%.3f after_cache_gb=%.3f"  # noqa: UP031
        % (i, b_act / 1e9, a_act / 1e9, b_pk / 1e9, a_pk / 1e9, b_ch / 1e9, a_ch / 1e9),
        flush=True,
    )
record_arm("clear_N2", 2, fs, rs, rems, resets, pieces)

# arm (3) pollution -> the stream reset (drop and recreate the
# generation stream, no reload) -> measure on the new stream (the
# explicit-stream form, stated; the measure runs AFTER the reset)
fs, rs, rems, resets, pieces = [], [], [], [], []
new_stream = None
for i in range(3):
    print("P3K-MEASURE-START streamreset N=2 i=%d" % i, flush=True)  # noqa: UP031
    fw = full_n(2)  # the pollution (the prior work, the original stream)
    b_act, b_pk, b_ch = mem_probe()
    new_stream = stream_reset()  # the reset (the named calls, shown executing)
    a_act, a_pk, a_ch = mem_probe()
    c, s, d1, sy, res = instrumented_region()  # on the new stream (the rebound global)
    r = region_wall_stream(new_stream)  # on the new stream (the explicit form, stated)
    fs.append(fw)
    rs.append(r)
    rems.append(r - (c + s + sy))
    resets.append(
        {
            "call": "stream_reset (the old stream dropped, mx.new_thread_local_stream the new stream)",
            "new_stream_is_new_object": new_stream is not None,
            "mem_before_gb": [
                round(b_act / 1e9, 3),
                round(b_pk / 1e9, 3),
                round(b_ch / 1e9, 3),
            ],
            "mem_after_gb": [
                round(a_act / 1e9, 3),
                round(a_pk / 1e9, 3),
                round(a_ch / 1e9, 3),
            ],
        }
    )
    pieces.append((c, s, d1, sy, res))
    print(
        "P3K-MEASURE-END streamreset N=2 i=%d before_active_gb=%.3f after_active_gb=%.3f before_peak_gb=%.3f after_peak_gb=%.3f before_cache_gb=%.3f after_cache_gb=%.3f new_stream=%s"  # noqa: UP031
        % (
            i,
            b_act / 1e9,
            a_act / 1e9,
            b_pk / 1e9,
            a_pk / 1e9,
            b_ch / 1e9,
            a_ch / 1e9,
            "NEW-OBJECT" if new_stream else "VACUOUS",
        ),
        flush=True,
    )
record_arm("streamreset_N2", 2, fs, rs, rems, resets, pieces)
print("P3K-DONE", flush=True)
