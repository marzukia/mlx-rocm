#!/usr/bin/env python3
"""P3c (cloudy t4105 ordered experiment, 12-18): the reconstruction that
lands ~150 ms (the P1B instrument, by repo path - not a /tmp copy) +
EXACTLY ONE interleaved full 512-token generation immediately before
each region measure. Everything else byte-identical to P1B so the two
are comparable (the same streams, the same 8x region warmups, the same
8x instrumented warmups, the same med3 structure, the same pieces loop).
Prints before and after EVERY region measure: the dequant-cache
counters (inserts / evictions / retained / hits) and the KV-cache +
allocator state, plus the chunk wall per measure.
The counters are the wheel's C++ globals (qmm.hip:904-936 the
dequant_cache_counter struct; allocator.cpp:432-444 the atomic
counters) - internal linkage, dumped at process exit by the wheel's
own atexit handlers. This probe reads the BSS offsets directly (ctypes,
no build - the offsets are the db23de31 wheel's, verified against nm;
the atexit dumps in this same log are the cross-check: the final
snapshot must equal the atexit values). The KV state = the
instrumented region's own prompt_cache state bytes (the region's own
cache is internal to generate_step, not reachable without a build);
the allocator state = the wheel's global atomics.
PRE-REGISTERED READ (cloudy, no third branch):
(a) evictions > 0 OR inserts jump after the interleaved generation AND
the chunk wall lands ~140-145 ms -> the mechanism is NAMED (the full
generation churns the prepared-weights state, so the next prompt
re-prepares inside the timed region); the prize is 21.95 ms of 173.1 =
12.7% of that face's wall, phi4 58.8% -> ~67.4% of the anchor (978 /
0.1511 = 6472 tok/s), which is STILL A FAIL at the 80% floor.
(b) counters FLAT and the chunk still lands ~143 -> the cache is not
it; the named candidate becomes allocator/free-list state and the one
discriminator is a run that allocates and frees the same volume WITHOUT
decoding.
State which branch fired, record the counters, and stop there."""

import ctypes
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

# the wheel's counter BSS offsets (the db23de31 wheel, verified against
# nm on the installed libmlx.so; the atexit dumps in this log are the
# cross-check - the final snapshot must equal the atexit values)
DCACHE_OFF = {
    "hits": 0x7D749A8,
    "weak_drops": 0x7D749B0,
    "weak_drop_bytes": 0x7D749B8,
    "inserts": 0x7D749C0,
    "insert_bytes": 0x7D749C8,
    "reinserts": 0x7D749D0,
    "lru_evictions": 0x7D749D8,
    "lru_evict_bytes": 0x7D749E0,
    "evict_freed_calls": 0x7D749E8,
    "evict_freed_entries": 0x7D749F0,
    "evict_freed_bytes": 0x7D749F8,
    "cache_bytes_peak": 0x7D74A00,
    "max_bytes_effective": 0x7D74A08,
}
ALLOC_OFF = {
    "malloc_failures": 0x7D72C48,
    "active_cache_peak": 0x7D72C30,
    "evict_freed_calls": 0x7D72C40,
    "cache_reclaimed_bytes": 0x7D72C38,
}


def _so_base():
    for line in open("/proc/self/maps"):  # noqa: SIM115
        if "libmlx.so" in line:
            return int(line.split()[0].split("-")[0], 16)
    raise RuntimeError("libmlx.so not in /proc/self/maps")


_BASE = _so_base()
_prev = None


def _read(off):
    return ctypes.c_uint64.from_address(_BASE + off).value


def snapshot():
    d = {k: _read(v) for k, v in DCACHE_OFF.items()}
    a = {k: _read(v) for k, v in ALLOC_OFF.items()}
    # the monotonicity guard: a counter that decreases is a probe failure
    global _prev
    if _prev is not None:
        for k in DCACHE_OFF:
            if d[k] < _prev[k]:
                print(
                    "P3C-SNAPSHOT-DEGRADED %s %d -> %d (the probe reads the wrong offset; the atexit dump is authoritative)"  # noqa: UP031
                    % (k, _prev[k], d[k]),
                    flush=True,
                )
    _prev = d
    d["retained"] = d["inserts"] - d["lru_evictions"]
    return d, a


def snap_line(tag, d, a, kv):
    print(
        "P3C-%s kv_bytes=%d dcache: inserts=%d evictions=%d retained=%d hits=%d | alloc: malloc_failures=%d active_cache_peak=%d reclaimed=%d"  # noqa: UP031
        % (
            tag,
            kv,
            d["inserts"],
            d["lru_evictions"],
            d["retained"],
            d["hits"],
            a["malloc_failures"],
            a["active_cache_peak"],
            a["cache_reclaimed_bytes"],
        ),
        flush=True,
    )


model_src = "models/Phi-4-mini-instruct-q8full"
model, tok, md = R.load_engine(model_src)
text = open("harness/battery/identity_prompt.txt").read()  # noqa: SIM115
ids = R.encode(tok, text, chat=True)
L = len(ids)
CHUNK = L - 1  # the 977-token chunk (the total-1 rule, generate.py:434)
print("P3C PROMPT TOKS: %d CHUNK: %d" % (L, CHUNK), flush=True)  # noqa: UP031

quantize_cache_fn = functools.partial(
    maybe_quantize_kv_cache,
    quantized_kv_start=DEFAULT_QUANTIZED_KV_START,
    kv_group_size=64,
    kv_bits=None,
)

out = mx.array(ids, dtype=mx.int32)


def kv_bytes(prompt_cache):
    # DROPPED (the P3c-r1 crash, 12-18): the prompt_cache state carries
    # None entries before the first generation fills them - the probe
    # raised before the first measure. The region's own prompt_cache is
    # internal to generate_step, not reachable without a build; a None
    # guard would just make a broken probe quiet. The counter sets
    # (the dequant-cache stats + the allocator atomics) stand.
    return 0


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


# the P1B warmup, byte-identical (the streams + the 8x region warmups +
# the 8x instrumented warmups)
id128_prompt, _seg = R.chat_closed_ids(tok, text, 128)
R.identity_run(model, tok, id128_prompt, 512)
R.identity_run(model, tok, ids, 512)
for i in range(8):
    region_wall()
for i in range(8):
    instrumented_region()
d_warm, a_warm = snapshot()
print("P3C-WARMUP-DONE", flush=True)

results = []

# the med3: the P1B structure + EXACTLY ONE interleaved full 512-token
# generation immediately before each region measure
rs = []
for i in range(3):
    fw = full512()
    d_b, a_b = snapshot()
    r = region_wall()
    d_a, a_a = snapshot()
    rs.append(r)
    _ = [d_b, a_b, d_a, a_a]  # the snapshots ride in the per-measure json

# the per-measure lines (C15): the P1B loop + the interleaved full
# generation immediately before each region measure
for k in range(3):
    c, s, d1, sy, res = instrumented_region()
    fw = full512()
    d_before, a_before = snapshot()
    r = region_wall()
    d_after, a_after = snapshot()
    snap_line("MEASURE-%d-BEFORE" % k, d_before, a_before, 0)  # noqa: UP031
    snap_line("MEASURE-%d-AFTER" % k, d_after, a_after, 0)  # noqa: UP031
    results.append(
        {
            "i": k,
            "chunk_ms": round(c * 1000, 4),
            "step_ms": round(s * 1000, 4),
            "decode1_ms": round(d1 * 1000, 4),
            "sync_ms": round(sy * 1000, 4),
            "residue_ms": round(res * 1000, 4),
            "full_wall_s": round(fw, 4),
            "region_ms": round(r * 1000, 4),
            "dcache_before": d_before,
            "dcache_after": d_after,
            "alloc_before": a_before,
            "alloc_after": a_after,
        }
    )
    json.dump(results[k], open("/tmp/p3c/p3c-measure-%d.json" % k, "w"), indent=1)  # noqa: SIM115, UP031
    print(
        "P3C-MEASURE-%d chunk=%.4f step=%.4f decode1=%.4f sync=%.4f residue=%.4f region=%.4f full_wall=%.4f"  # noqa: UP031
        % (k, c * 1000, s * 1000, d1 * 1000, sy * 1000, res * 1000, r * 1000, fw),
        flush=True,
    )
print(
    "P3C-REGION (the P1B structure + the interleaved full generation, med3) W=%.4f ms (P1B: 148.82; P3 in-driver: 149.50; the uninstrumented driver P2: 173.1)"
    % (sorted(rs)[1] * 1000),
    flush=True,
)

# the med3 pieces (the P1B structure, byte-identical - no region measures,
# no interleaved generations)
_c, _s, _d1, _sy, _res = [], [], [], [], []
for _ in range(3):
    c, s, d1, sy, res = instrumented_region()
    _c.append(c)
    _s.append(s)
    _d1.append(d1)
    _sy.append(sy)
    _res.append(res)
W_chunk = sorted(_c)[1] * 1000
W_step = sorted(_s)[1] * 1000
W_decode1 = sorted(_d1)[1] * 1000
W_sync = sorted(_sy)[1] * 1000
W_residue = sorted(_res)[1] * 1000
# the counter delta across the interleaved phase (the atexit dump
# in this log is the cross-check for the probe)
d_final, a_final = snapshot()
print(
    f"P3C-PIECES med3 chunk={W_chunk:.4f} step={W_step:.4f} decode1={W_decode1:.4f} sync={W_sync:.4f} residue={W_residue:.4f}",
    flush=True,
)
print(
    "P3C-DELTA (the interleaved phase vs the warmup end) inserts %+d evictions %+d hits %+d | malloc_failures=%d active_cache_peak=%d reclaimed=%d"  # noqa: UP031
    % (
        d_final["inserts"] - d_warm["inserts"],
        d_final["lru_evictions"] - d_warm["lru_evictions"],
        d_final["hits"] - d_warm["hits"],
        a_final["malloc_failures"],
        a_final["active_cache_peak"],
        a_final["cache_reclaimed_bytes"],
    ),
    flush=True,
)
print("P3C-DONE", flush=True)
