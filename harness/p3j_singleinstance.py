#!/usr/bin/env python3
"""P3j (cloudy 12-18, the single-instance redesign - this is why it
fits: the question was per-instance or process-wide, and it does not
need two instances at once; the GRADED regime, the dequant cache ON
as always): P3h is CANCELLED (both attempts fail on an infeasible
design - two resident phi4 instances do not fit on this card in any
configuration we own; the two-instance arm is dead). Arms, med3 each,
one run, ~2 min, one directory per attempt:
(1) polluted control: prior N=2 work, then measure - expect the +12 ms
class (this arm is the internal validity check; if it does NOT
reproduce the pollution, the run is void and it is said so);
(2) free and reload: after the prior work, delete the model instance,
then load ONE fresh instance (never two resident) and measure;
(3) free, reload, and a pool release: same as (2) plus an explicit
allocator pool release before the measure - the named call in the
log: mx.clear_cache() (the allocator's cached-buffer release - the
pool release); if the wheel exposes no release call, the arm is
dropped and it is said in one line rather than improvising a second
workaround (the wheel exposes mx.clear_cache(), stated in the log).
PRE-REGISTERED (the asymmetry is the point): (2) clean -> the
carried state is INSTANCE-OWNED (a fix path exists: reset or recreate
the instance's state); (2) polluted but (3) clean -> the ALLOCATOR
POOL retains it (fix path: release/reuse policy); (2) AND (3)
polluted -> it is below both, in the DEVICE/BACKEND LAYER, and that
is the honest answer - the hunt then goes to the per-op timing (the
P5c split), not to another instance trick. No fourth arm, and no
machine framing in the root-cause line. The prior work (the full(2)
on the original instance A) is shared between arms (2) and (3) - the
state under test is the process-wide residue of A's full(2); if arm
(2) is clean and arm (3) is polluted, that is a protocol artifact
(the pool release should only clean, not pollute), stated. NO NEW
PROBES: the per-measure memory triple (mx.get_active_memory /
get_peak_memory / get_cache_memory) + the [gemm-decide] count per
measure (the markers, the launcher's post-run count) are enough; the
wheel's atexit dumps are the counters, the P1B bank's dump the
baseline (the dequant cache is ON: the working-set class is retained,
as always)."""

import functools
import json
import os
import sys
import time

os.chdir(os.environ.get("P3J_CWD", os.path.expanduser("~/mlx-rocm")))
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
model, tok, md = R.load_engine(model_src)  # instance A (the original)
text = open("harness/battery/identity_prompt.txt").read()  # noqa: SIM115
ids = R.encode(tok, text, chat=True)
L = len(ids)
CHUNK = L - 1  # the 977-token chunk (the total-1 rule, generate.py:434)
print("P3J PROMPT TOKS: %d CHUNK: %d" % (L, CHUNK), flush=True)  # noqa: UP031

quantize_cache_fn = functools.partial(
    maybe_quantize_kv_cache,
    quantized_kv_start=DEFAULT_QUANTIZED_KV_START,
    kv_group_size=64,
    kv_bits=None,
)

out = mx.array(ids, dtype=mx.int32)


def mem_probe():
    # the allocator state per measure (the audit's free addition; the
    # top-level, non-deprecated getters)
    return (mx.get_active_memory(), mx.get_peak_memory(), mx.get_cache_memory())


def region_wall(m):
    # the battery's exact timed region (run.py:463-468), byte-identical
    t0 = time.perf_counter()
    R.identity_run(m, tok, ids, 1)
    return time.perf_counter() - t0


def full_n(m, n):
    # the interleaved full N-token generation (the driver's own call),
    # wall-timed - the real generation
    t0 = time.perf_counter()
    R.identity_run(m, tok, ids, n)
    return time.perf_counter() - t0


def instrumented_region(m):
    # the P1B instrument, byte-identical (the stream-context fix: the
    # model calls run in the battery's generation_stream context - the
    # second-key-set OOM class is avoided)
    prompt_cache = make_prompt_cache(m, max_kv_size=None)
    with mx.stream(generation_stream):
        t0 = time.perf_counter()
        processed = out[:CHUNK]
        logits = m(processed[None], cache=prompt_cache)
        quantize_cache_fn(prompt_cache)
        mx.eval([c.state for c in prompt_cache])
        mx.clear_cache()
        t_chunk = time.perf_counter() - t0
        t1 = time.perf_counter()
        logits = m(out[CHUNK : CHUNK + 1][None], cache=prompt_cache)
        quantize_cache_fn(prompt_cache)
        logprobs = logits[:, -1, :] - mx.logsumexp(logits[:, -1, :], keepdims=True)
        y = greedy_sampler(logprobs)
        mx.async_eval(y, logprobs)
        t_step = time.perf_counter() - t1
        t2 = time.perf_counter()
        next_logits = m(y[None], cache=prompt_cache)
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
    region_wall(model)
for i in range(8):
    instrumented_region(model)
print("P3J-WARMUP-DONE", flush=True)
print(
    "P3J-POOL-RELEASE-CALL mx.clear_cache() (the allocator's cached-buffer release - the pool release; the wheel exposes it, stated)",
    flush=True,
)

OUTDIR = os.environ.get("P3J_OUT", "/tmp/p3j_a1")


def med3(xs):
    return sorted(xs)[1]


def record_arm(arm, n, fs, rs, rems, mems, pieces, region_only=False):
    record = {
        "arm": arm,
        "N": n,
        "full_walls_s": [round(x, 6) for x in fs],
        "region_ms": [round(x * 1000, 4) for x in rs],
        "remainder_ms": (None if region_only else [round(x * 1000, 4) for x in rems]),
        "mem_gb": {
            "active": [round(x[0] / 1e9, 3) for x in mems],
            "peak": [round(x[1] / 1e9, 3) for x in mems],
            "cache": [round(x[2] / 1e9, 3) for x in mems],
        },
        "med3": {
            "full_wall_s": round(med3(fs), 6) if fs else None,
            "region_ms": round(med3(rs) * 1000, 4),
            "remainder_ms": (None if region_only else round(med3(rems) * 1000, 4)),
        },
        "pieces_med3_ms": {
            k: (round(med3(v) * 1000, 4) if not region_only else None)
            for k, v in zip(
                ("chunk", "step", "decode1", "sync", "residue"),
                zip(*pieces) if pieces else [],
            )
        },
    }
    path = os.path.join(OUTDIR, f"{arm}.json")
    with open(path, "w") as f:
        json.dump(record, f, indent=1)
    print(
        "P3J-ARM %s N=%d full_wall_med3=%.4f s region_med3=%.4f ms remainder_med3=%s file=%s"  # noqa: UP031
        % (
            arm,
            n,
            med3(fs) if fs else 0.0,
            med3(rs) * 1000,
            (
                "N-A (region-only arm)"
                if region_only
                else "%.4f ms" % (med3(rems) * 1000)
            ),
            path,
        ),
        flush=True,
    )


# arm (1) the polluted control (the internal validity check: expect the
# +12 ms class; if it does not reproduce the pollution, the run is void)
fs, rs, rems, mems, pieces = [], [], [], [], []
for i in range(3):
    print("P3J-MEASURE-START polluted N=2 i=%d" % i, flush=True)  # noqa: UP031
    c, s, d1, sy, res = instrumented_region(model)
    fw = full_n(model, 2)
    r = region_wall(model)
    act, pk, ch = mem_probe()
    fs.append(fw)
    rs.append(r)
    rems.append(r - (c + s + sy))
    mems.append((act, pk, ch))
    pieces.append((c, s, d1, sy, res))
    print(
        "P3J-MEASURE-END polluted N=2 i=%d active_gb=%.3f peak_gb=%.3f cache_gb=%.3f"  # noqa: UP031
        % (i, act / 1e9, pk / 1e9, ch / 1e9),
        flush=True,
    )
record_arm("polluted_N2", 2, fs, rs, rems, mems, pieces)

# arm (2) free and reload: after the prior work, delete A, load ONE
# fresh instance (never two resident), measure on the fresh one
fw = full_n(model, 2)  # the prior work (shared with arm 3, stated)
del model  # free the original instance
model_b, _, _ = R.load_engine(model_src)  # the fresh instance (one resident)
fs, rs, rems, mems, pieces = [], [], [], [], []
for i in range(3):
    print("P3J-MEASURE-START freereload N=2 i=%d" % i, flush=True)  # noqa: UP031
    c, s, d1, sy, res = instrumented_region(model_b)
    r = region_wall(model_b)
    act, pk, ch = mem_probe()
    rs.append(r)
    rems.append(r - (c + s + sy))
    mems.append((act, pk, ch))
    pieces.append((c, s, d1, sy, res))
    print(
        "P3J-MEASURE-END freereload N=2 i=%d active_gb=%.3f peak_gb=%.3f cache_gb=%.3f"  # noqa: UP031
        % (i, act / 1e9, pk / 1e9, ch / 1e9),
        flush=True,
    )
record_arm("freereload_N2", 2, [fw, fw, fw], rs, rems, mems, pieces)

# arm (3) free, reload, and a pool release: same as (2) plus an
# explicit allocator pool release (the named call: mx.clear_cache())
# before the measure
del model_b  # free the fresh instance
model_c, _, _ = R.load_engine(model_src)  # the fresh instance (one resident)
t0 = time.perf_counter()
mx.clear_cache()  # the pool release (the named call, shown executing)
release_wall = time.perf_counter() - t0
print(
    f"P3J-POOL-RELEASE wall={release_wall:.5f} s (mx.clear_cache() executed)",
    flush=True,
)
fs, rs, rems, mems, pieces = [], [], [], [], []
for i in range(3):
    print("P3J-MEASURE-START freereloadrelease N=2 i=%d" % i, flush=True)  # noqa: UP031
    c, s, d1, sy, res = instrumented_region(model_c)
    r = region_wall(model_c)
    act, pk, ch = mem_probe()
    rs.append(r)
    rems.append(r - (c + s + sy))
    mems.append((act, pk, ch))
    pieces.append((c, s, d1, sy, res))
    print(
        "P3J-MEASURE-END freereloadrelease N=2 i=%d active_gb=%.3f peak_gb=%.3f cache_gb=%.3f"  # noqa: UP031
        % (i, act / 1e9, pk / 1e9, ch / 1e9),
        flush=True,
    )
record_arm("freereloadrelease_N2", 2, [fw, fw, fw], rs, rems, mems, pieces)
print("P3J-DONE", flush=True)
