#!/usr/bin/env python3
"""P3h (cloudy 12-18, the fresh-instance discriminator, 1 run,
~1-2 min): P3g fired branch (b) (the device-wide wait does not
restore the baseline: the cost is state carried across calls,
established by the presence of a decode step rather than by volume;
the queued-work class is dead on a proper instrument; the
[gemm-decide] count is constant 375 per measure - the library does
not re-decide plans in the slow region). What survives is state
carried across calls - not named yet ("state" is a placeholder, not
a mechanism). THIS RUN SEPARATES PER-INSTANCE FROM PROCESS-GLOBAL:
three arms, med3 each, one directory per attempt, DRY first, and
the device-wide wait variant KEPT as a control arm (it is now our
cleanest null):
(i) fresh instance: after the prior N=2 work, load a SECOND model
instance in the same process and measure the region on the fresh
one. Clean (~149) -> the carried state is per-instance; still +12 ms
-> it is process- or device-global.
(ii) cross pollution: do the N=2 prior work on a throwaway instance,
then measure the region on the ORIGINAL instance that never ran it.
Polluted -> the state is shared (allocator pool / backend handles);
clean -> it is per-instance, and arm (i) becomes the fix path.
(iii) an in-run N=1 repeat at the END of the sequence, to bound
drift inside the run (the 3.2 ms position signal measured at N=1 in
P3f rides on the record every time).
NO NEW PROBES: the per-measure memory triple (mx.get_active_memory /
get_peak_memory / get_cache_memory) + the [gemm-decide] count per
measure (the P3G-MEASURE-START/END markers, the launcher's post-run
count) are enough. The wheel's OWN atexit dumps
([qmm-dcache-stats] + [rocm-alloc-stats]) are the counters, the P1B
bank's dump the baseline. THE P3g PROTOCOL CONTROL (the same-instance
N=2 arm, the +12 ms reference in this process) rides as arm (0).
PRE-REGISTERED READ (no third branch):
(a) the fresh instance's region is clean (~149 class) AND the cross
arm is clean -> the carried state is PER-INSTANCE (arm (i) is the
fix path: a fresh instance for the graded prefill, or the
instance-level teardown);
(b) the fresh instance's region is still +12 ms (the ~161 class)
AND/OR the cross arm is polluted -> the state is PROCESS-GLOBAL
(allocator pool / backend handles - the dequant cache is exonerated
by the flat counters) - the next discriminator is the subsystem
identification (the allocator vs the backend/hipblaslt handles),
brought as a design before it runs.
No "state" as an answer, no machine framing."""

import functools
import json
import os
import sys
import time

os.chdir(os.environ.get("P3H_CWD", os.path.expanduser("~/mlx-rocm")))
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
print("P3H PROMPT TOKS: %d CHUNK: %d" % (L, CHUNK), flush=True)  # noqa: UP031

quantize_cache_fn = functools.partial(
    maybe_quantize_kv_cache,
    quantized_kv_start=DEFAULT_QUANTIZED_KV_START,
    kv_group_size=64,
    kv_bits=None,
)

out = mx.array(ids, dtype=mx.int32)


def device_wait():
    # the device-wide wait (the named call: the wheel's top-level
    # device sync - it waits for in-flight work on the device, in
    # contrast to the P3b drain = the stream-scoped mx.eval() on the
    # generation stream, which only waits for work enqueued on that
    # stream)
    t0 = time.perf_counter()
    mx.synchronize()
    return time.perf_counter() - t0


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
print("P3H-WARMUP-DONE", flush=True)
print(
    "P3H-WAIT-CALL mx.synchronize() (the wheel's top-level device sync - it waits for in-flight work on the device, in contrast to the P3b drain = the stream-scoped mx.eval() on the generation stream, which only waits for work enqueued on that stream)",
    flush=True,
)

OUTDIR = os.environ.get("P3H_OUT", "/tmp/p3h_a1")


def med3(xs):
    return sorted(xs)[1]


def record_arm(arm, n, fs, rs, rems, waits, mems, pieces, shared_full=None):
    record = {
        "arm": arm,
        "N": n,
        "full_walls_s": [round(x, 6) for x in fs],
        "shared_full_wall_s": (
            round(shared_full, 6) if shared_full is not None else None
        ),
        "region_ms": [round(x * 1000, 4) for x in rs],
        "remainder_ms": [round(x * 1000, 4) for x in rems],
        "wait_walls_s": [round(x, 6) for x in waits],
        "mem_gb": {
            "active": [round(x[0] / 1e9, 3) for x in mems],
            "peak": [round(x[1] / 1e9, 3) for x in mems],
            "cache": [round(x[2] / 1e9, 3) for x in mems],
        },
        "med3": {
            "full_wall_s": (
                round(shared_full, 6) if shared_full is not None else round(med3(fs), 6)
            ),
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
    path = os.path.join(OUTDIR, f"{arm}.json")
    with open(path, "w") as f:
        json.dump(record, f, indent=1)
    fw_med3 = round(shared_full, 6) if shared_full is not None else round(med3(fs), 6)
    print(
        "P3H-ARM %s N=%d full_wall_med3=%.6f s region_med3=%.4f ms remainder_med3=%.4f ms wait_med3=%.5f s file=%s"  # noqa: UP031
        % (arm, n, fw_med3, med3(rs) * 1000, med3(rems) * 1000, med3(waits), path),
        flush=True,
    )
    print(
        "P3H-ARM-MEASURES %s N=%d full=%s region=%s rem=%s"  # noqa: UP031
        % (
            arm,
            n,
            [f"{x:.4f}" for x in fs],
            ["%.4f" % (x * 1000) for x in rs],
            ["%.4f" % (x * 1000) for x in rems],
        ),
        flush=True,
    )


# arm (ii) FIRST (cross pollution: A must not have run the prior work
# itself - its warmup ended on the prefill class, the burned-off state
# per the P3f N=1 clean class): the N=2 prior work on a throwaway
# instance, then the region on the ORIGINAL instance
fs, rs, rems, waits, mems, pieces = [], [], [], [], [], []
model_c, _, _ = R.load_engine(model_src)  # the throwaway instance
fw = full_n(
    model_c, 2
)  # the N=2 prior work, once (the shared prior work for all three measures)
for i in range(3):
    print("P3H-MEASURE-START cross N=2 i=%d" % i, flush=True)  # noqa: UP031
    r = region_wall(model)
    act, pk, ch = mem_probe()
    rs.append(r)
    rems.append(r - 0.0)  # the cross arm: the region only (no instrument on A, stated)
    waits.append(0.0)
    mems.append((act, pk, ch))
    pieces.append((0.0, 0.0, 0.0, 0.0, 0.0))
    print(
        "P3H-MEASURE-END cross N=2 i=%d active_gb=%.3f peak_gb=%.3f cache_gb=%.3f"  # noqa: UP031
        % (i, act / 1e9, pk / 1e9, ch / 1e9),
        flush=True,
    )
record_arm("cross_N2", 2, fs, rs, rems, waits, mems, pieces, shared_full=fw)

# arm (i) fresh instance: the prior N=2 work on A, then the fresh
# instance's region (one fresh load, the 3 measures share the fresh
# instance - the inter-measure state is the N=1 class, the clean
# class per P3f, stated)
fs, rs, rems, waits, mems, pieces = [], [], [], [], [], []
fw = full_n(model, 2)  # the prior N=2 work on A, once (the shared prior work)
model_b, _, _ = R.load_engine(model_src)  # the fresh instance
for i in range(3):
    print("P3H-MEASURE-START fresh N=2 i=%d" % i, flush=True)  # noqa: UP031
    c, s, d1, sy, res = instrumented_region(model_b)
    r = region_wall(model_b)
    act, pk, ch = mem_probe()
    rs.append(r)
    rems.append(r - (c + s + sy))
    waits.append(0.0)
    mems.append((act, pk, ch))
    pieces.append((c, s, d1, sy, res))
    print(
        "P3H-MEASURE-END fresh N=2 i=%d active_gb=%.3f peak_gb=%.3f cache_gb=%.3f"  # noqa: UP031
        % (i, act / 1e9, pk / 1e9, ch / 1e9),
        flush=True,
    )
record_arm("fresh_N2", 2, fs, rs, rems, waits, mems, pieces, shared_full=fw)

# arm (i-wait) the device-wide wait control (the cleanest null): the
# same as arm (i) with a device-wide wait before each region measure
fs, rs, rems, waits, mems, pieces = [], [], [], [], [], []
fw = full_n(model, 2)  # the prior N=2 work on A, once (the shared prior work)
model_b2, _, _ = R.load_engine(model_src)  # the fresh instance
for i in range(3):
    print("P3H-MEASURE-START freshwait N=2 i=%d" % i, flush=True)  # noqa: UP031
    c, s, d1, sy, res = instrumented_region(model_b2)
    w = device_wait()
    r = region_wall(model_b2)
    act, pk, ch = mem_probe()
    rs.append(r)
    rems.append(r - (c + s + sy))
    waits.append(w)
    mems.append((act, pk, ch))
    pieces.append((c, s, d1, sy, res))
    print(
        "P3H-MEASURE-END freshwait N=2 i=%d active_gb=%.3f peak_gb=%.3f cache_gb=%.3f wait_wall_s=%.5f"  # noqa: UP031
        % (i, act / 1e9, pk / 1e9, ch / 1e9, w),
        flush=True,
    )
record_arm("freshwait_N2", 2, fs, rs, rems, waits, mems, pieces, shared_full=fw)

# arm (0) the P3g protocol control (the same-instance N=2, the +12 ms
# reference in this process)
fs, rs, rems, waits, mems, pieces = [], [], [], [], [], []
for i in range(3):
    print("P3H-MEASURE-START control N=2 i=%d" % i, flush=True)  # noqa: UP031
    c, s, d1, sy, res = instrumented_region(model)
    fw = full_n(model, 2)
    r = region_wall(model)
    act, pk, ch = mem_probe()
    fs.append(fw)
    rs.append(r)
    rems.append(r - (c + s + sy))
    waits.append(0.0)
    mems.append((act, pk, ch))
    pieces.append((c, s, d1, sy, res))
    print(
        "P3H-MEASURE-END control N=2 i=%d active_gb=%.3f peak_gb=%.3f cache_gb=%.3f"  # noqa: UP031
        % (i, act / 1e9, pk / 1e9, ch / 1e9),
        flush=True,
    )
record_arm("control_N2", 2, fs, rs, rems, waits, mems, pieces)

# arm (iii) the in-run N=1 repeat at the END of the sequence (the
# drift bound: the 3.2 ms position signal rides on the record every
# time)
fs, rs, rems, waits, mems, pieces = [], [], [], [], [], []
for i in range(3):
    print("P3H-MEASURE-START tailN1 N=1 i=%d" % i, flush=True)  # noqa: UP031
    c, s, d1, sy, res = instrumented_region(model)
    fw = full_n(model, 1)
    r = region_wall(model)
    act, pk, ch = mem_probe()
    fs.append(fw)
    rs.append(r)
    rems.append(r - (c + s + sy))
    waits.append(0.0)
    mems.append((act, pk, ch))
    pieces.append((c, s, d1, sy, res))
    print(
        "P3H-MEASURE-END tailN1 N=1 i=%d active_gb=%.3f peak_gb=%.3f cache_gb=%.3f"  # noqa: UP031
        % (i, act / 1e9, pk / 1e9, ch / 1e9),
        flush=True,
    )
record_arm("tailN1", 1, fs, rs, rems, waits, mems, pieces)
print("P3H-DONE", flush=True)
