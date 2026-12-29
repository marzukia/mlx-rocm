#!/usr/bin/env python3
"""P3l (cloudy 12-18, the queue S1, 1 run, ~1.5-2 min, the graded
regime, the dequant cache ON as always, the c2b venv db23de31):
P3k fired branch (a) at N=2 - mx.clear_cache() cleared the +12 ms
penalty (160.81 -> 149.49), read as the compiled-kernel/graph cache.
But mx.clear_cache() releases the allocator's cached buffers (the
0.124 GB cache class, the memory triple evidenced in P3k), so the
N=512 full-working-set class discriminates what clear_cache releases
from what a plain large allocate+free churns:
(1) N=512 control (the prior work, then measure): the internal
validity check - if it does NOT land the ~173 ms class (the P2/P3b/
P3d graded wall 173.1/172.48/173.57, the P3f N=512 172.37/172.92
class), the run is VOID and it is reported as void;
(2) N=512 prior work -> mx.clear_cache() (the named call, shown
executing) -> measure: if it clears the control back to the ~161
class, the carrier is what clear_cache releases;
(3) N=512 prior work -> ONE 124 MB buffer allocated + zero-filled +
freed (the same volume class the P3k cache triple showed before the
reset: 0.124 GB - one bf16 buffer, 65536000 elements, the named
action) -> measure: if IT clears the control, the carrier is the
allocator's free-list/pool state (the large-block churn), not the
cache content; if only (2) clears, the carrier is specifically what
mx.clear_cache() releases.
EVIDENCE RULE (per action, printed in that arm's own log lines):
the memory triple (mx.get_active_memory / get_peak_memory /
get_cache_memory) immediately BEFORE and AFTER the action, so a call
that changes nothing is recorded as VACUOUS (the P3j arm-3
lesson, on the record). THE EFFECT IS STATED AS THE REGION WALL vs
THE N=512 CONTROL, AND THE DELTA AGAINST THE BASELINE CLASS -
BOTH NUMBERS, NEVER ONE. NO NEW PROBES beyond the evidence rule
(the per-measure memory triple + the [gemm-decide] count per measure
via the markers are enough; the wheel's atexit dumps are the
counters, the P1B bank's dump the baseline - the dequant cache is
ON: the working-set class is retained, as always).
PRE-REGISTERED READ (the asymmetry is the point):
(a) (2) clears AND (3) clears -> the carrier is the allocator
free-list/pool state (the large-block churn); the fix path is the
allocator (pre-size / stop reclaim inside the timed region);
(b) (2) clears AND (3) does NOT -> the carrier is specifically what
mx.clear_cache() releases (the compiled-kernel/graph cache class);
the fix is one call in our own path;
(c) NEITHER clears at N=512 -> the N=2 read does not extend to the
full working set; the penalty at N=512 is the prior-work volume
class (the P3f branch (a) mechanism, the queue/teardown cost),
stated as such; the hunt goes to the per-op timing (the P5c split).
No fourth arm, and no machine framing in the root-cause line."""

import functools
import gc
import json
import os
import sys
import time

os.chdir(os.environ.get("P3L_CWD", os.path.expanduser("~/mlx-rocm")))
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
print("P3L PROMPT TOKS: %d CHUNK: %d" % (L, CHUNK), flush=True)  # noqa: UP031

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
print("P3L-WARMUP-DONE", flush=True)
print(
    "P3L-ACTIONS (2) mx.clear_cache() (the named call, the compiled-kernel/graph-cache + cached-buffer release) + (3) one 124 MB bf16 buffer (65536000 elements) allocated + zero-filled + freed (the volume class the P3k cache triple showed before the reset: 0.124 GB, the named action)",
    flush=True,
)

OUTDIR = os.environ.get("P3L_OUT", "/tmp/p3l_a1")
os.makedirs(OUTDIR, exist_ok=True)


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
        "P3L-ARM %s N=%d full_wall_med3=%.4f s region_med3=%.4f ms remainder_med3=%.4f ms file=%s"  # noqa: UP031
        % (arm, n, med3(fs) if fs else 0.0, med3(rs) * 1000, med3(rems) * 1000, path),
        flush=True,
    )


# arm (1) the N=512 control (the internal validity check: expect the
# ~173 ms class, the P2/P3b/P3d graded wall; if it does NOT land
# there, the run is VOID and it is reported as void). THE P3f/P3k
# PROTOCOL INVARIANT: the prior work is the LAST action before the
# region wall (the instrumented region's internal mx.clear_cache() is
# the P3k carrier - if it runs between the prior work and the region
# wall, it clears the penalty and the control reads the clean class;
# the a1 run's 148.38 control was this artifact, on the record).
fs, rs, rems, resets, pieces = [], [], [], [], []
for i in range(3):
    print("P3L-MEASURE-START control N=512 i=%d" % i, flush=True)  # noqa: UP031
    c, s, d1, sy, res = instrumented_region()
    fw = full_n(
        512
    )  # the prior work (the pollution, the full working set, LAST before the region wall)
    r = region_wall()
    act, pk, ch = mem_probe()
    fs.append(fw)
    rs.append(r)
    rems.append(r - (c + s + sy))
    resets.append(
        {
            "mem_after_priorwork_gb": [
                round(act / 1e9, 3),
                round(pk / 1e9, 3),
                round(ch / 1e9, 3),
            ]
        }
    )
    pieces.append((c, s, d1, sy, res))
    print(
        "P3L-MEASURE-END control N=512 i=%d active_gb=%.3f peak_gb=%.3f cache_gb=%.3f"  # noqa: UP031
        % (i, act / 1e9, pk / 1e9, ch / 1e9),
        flush=True,
    )
record_arm("control_N512", 512, fs, rs, rems, resets, pieces)

# arm (2) N=512 prior work -> mx.clear_cache() (the named call) -> measure.
# The instrumented region runs BEFORE the prior work (the pieces are
# collected there; its internal clear is then upstream of the prior
# work, not between the reset and the region wall - the explicit
# reset is the only clear between the prior work and the region wall,
# the isolation stated).
fs, rs, rems, resets, pieces = [], [], [], [], []
for i in range(3):
    print("P3L-MEASURE-START clearcache N=512 i=%d" % i, flush=True)  # noqa: UP031
    c, s, d1, sy, res = instrumented_region()
    fw = full_n(512)  # the prior work (the pollution)
    b_act, b_pk, b_ch = mem_probe()
    mx.clear_cache()  # the reset (the named call, shown executing)
    a_act, a_pk, a_ch = mem_probe()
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
        "P3L-MEASURE-END clearcache N=512 i=%d before_active_gb=%.3f after_active_gb=%.3f before_peak_gb=%.3f after_peak_gb=%.3f before_cache_gb=%.3f after_cache_gb=%.3f"  # noqa: UP031
        % (i, b_act / 1e9, a_act / 1e9, b_pk / 1e9, a_pk / 1e9, b_ch / 1e9, a_ch / 1e9),
        flush=True,
    )
record_arm("clearcache_N512", 512, fs, rs, rems, resets, pieces)

# arm (3) N=512 prior work -> one 124 MB buffer allocated + freed
# (the named action, the volume class the P3k cache triple showed
# before the reset: 0.124 GB) -> measure (the instrumented region
# before the prior work, as arm 2 - the isolation stated).
fs, rs, rems, resets, pieces = [], [], [], [], []
for i in range(3):
    print("P3L-MEASURE-START alloffree N=512 i=%d" % i, flush=True)  # noqa: UP031
    c, s, d1, sy, res = instrumented_region()
    fw = full_n(512)  # the prior work (the pollution)
    b_act, b_pk, b_ch = mem_probe()
    buf = mx.zeros(65536000, dtype=mx.bfloat16)  # 124 MB bf16 (the named action)
    mx.eval(buf)
    del buf
    gc.collect()
    mx.eval()
    a_act, a_pk, a_ch = mem_probe()
    r = region_wall()
    fs.append(fw)
    rs.append(r)
    rems.append(r - (c + s + sy))
    resets.append(
        {
            "call": "one 124 MB bf16 buffer (65536000 elements) allocated + zero-filled + freed",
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
        "P3L-MEASURE-END alloffree N=512 i=%d before_active_gb=%.3f after_active_gb=%.3f before_peak_gb=%.3f after_peak_gb=%.3f before_cache_gb=%.3f after_cache_gb=%.3f"  # noqa: UP031
        % (i, b_act / 1e9, a_act / 1e9, b_pk / 1e9, a_pk / 1e9, b_ch / 1e9, a_ch / 1e9),
        flush=True,
    )
record_arm("alloffree_N512", 512, fs, rs, rems, resets, pieces)
print("P3L-DONE", flush=True)
