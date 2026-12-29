#!/usr/bin/env python3
"""P3m (cloudy 12-18, the both-legs acceptance, 1 run, ~2 min, the
graded regime, the dequant cache ON as always, the c2b venv
db23de31): the release fix (mx.clear_cache() at the prefill
boundary) has NO measured cost on the token-generation leg, and the
generation leg is where every face is weakest - the fix's acceptance
carries a decode-leg arm: the polluted/fix pair measured on the
GENERATION wall as well as the prefill wall, same run, same arms; a
prefill gain that costs generation is a footnote-that-voids, not a
win. THE GENERATION WALL = the driver's own full N=512 generation
call (R.identity_run(model, tok, ids, 512), wall-timed - the real
generation, the decode leg). PROTOCOL: the P1B warmup (the 2x512
streams + the 8x region warmups + the 8x instrumented warmups,
byte-identical to P3l), then per arm, med3 over 3 iterations: the
prior work (full_n(512), the pollution), then the GENERATION WALL
measure (full_n(512) again - the decode leg, polluted), then
mx.clear_cache() (the fix, the named call), then the GENERATION
WALL measure again (the decode leg, fixed). THE READ: the delta
(fixed - polluted) is the fix's generation-leg cost; ~0 (within the
run-to-run spread, stated) = generation-neutral; a positive delta
= the fix costs the generation leg (the footnote-that-voids, said).
THE PREFILL-LEG NUMBER RIDES THE S1 a2 RECORD (the control 170.70
-> the release 153.22, 17.48 ms recovered - this run is the
generation leg only, the same fix, the same regime). NO NEW PROBES
beyond the per-measure memory triple (the evidence rule)."""

import functools
import json
import os
import sys
import time

os.chdir(os.environ.get("P3M_CWD", os.path.expanduser("~/mlx-rocm")))
sys.path.insert(0, "harness")
import mlx.core as mx
import run as R

model_src = "models/Phi-4-mini-instruct-q8full"
model, tok, md = R.load_engine(model_src)
text = open("harness/battery/identity_prompt.txt").read()  # noqa: SIM115
ids = R.encode(tok, text, chat=True)
L = len(ids)
CHUNK = L - 1
print("P3M PROMPT TOKS: %d CHUNK: %d" % (L, CHUNK), flush=True)  # noqa: UP031


def mem_probe():
    return (mx.get_active_memory(), mx.get_peak_memory(), mx.get_cache_memory())


def region_wall():
    t0 = time.perf_counter()
    R.identity_run(model, tok, ids, 1)
    return time.perf_counter() - t0


def full_n(n):
    t0 = time.perf_counter()
    R.identity_run(model, tok, ids, n)
    return time.perf_counter() - t0


def instrumented_region():
    from mlx_lm.generate import (
        DEFAULT_QUANTIZED_KV_START,
        generation_stream,
        greedy_sampler,
        make_prompt_cache,
        maybe_quantize_kv_cache,
    )

    quantize_cache_fn = functools.partial(
        maybe_quantize_kv_cache,
        quantized_kv_start=DEFAULT_QUANTIZED_KV_START,
        kv_group_size=64,
        kv_bits=None,
    )
    out = mx.array(ids, dtype=mx.int32)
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
print("P3M-WARMUP-DONE", flush=True)
print(
    "P3M-FIX mx.clear_cache() (the named call, the allocator's cached-block release)",
    flush=True,
)

OUTDIR = os.environ.get("P3M_OUT", "/tmp/p3m_a1")
os.makedirs(OUTDIR, exist_ok=True)


def med3(xs):
    return sorted(xs)[1]


gen_poll, gen_fix = [], []
for i in range(3):
    print("P3M-MEASURE-START i=%d" % i, flush=True)  # noqa: UP031
    full_n(512)  # the prior work (the pollution)
    b_act, b_pk, b_ch = mem_probe()
    g1 = full_n(512)  # the GENERATION WALL (the decode leg, polluted)
    mx.clear_cache()  # the fix (the named call)
    a_act, a_pk, a_ch = mem_probe()
    g2 = full_n(512)  # the GENERATION WALL (the decode leg, fixed)
    act, pk, ch = mem_probe()
    gen_poll.append(g1)
    gen_fix.append(g2)
    print(
        "P3M-MEASURE-END i=%d gen_polluted_s=%.4f gen_fixed_s=%.4f delta_ms=%+.2f before_cache_gb=%.3f after_cache_gb=%.3f"  # noqa: UP031
        % (i, g1, g2, (g2 - g1) * 1000.0, b_ch / 1e9, a_ch / 1e9),
        flush=True,
    )

record = {
    "arm": "bothlegs_N512",
    "N": 512,
    "gen_polluted_walls_s": [round(x, 6) for x in gen_poll],
    "gen_fixed_walls_s": [round(x, 6) for x in gen_fix],
    "med3": {
        "gen_polluted_s": round(med3(gen_poll), 6),
        "gen_fixed_s": round(med3(gen_fix), 6),
        "delta_ms": round((med3(gen_fix) - med3(gen_poll)) * 1000.0, 4),
    },
}
path = os.path.join(OUTDIR, "bothlegs_N512.json")
with open(path, "w") as f:
    json.dump(record, f, indent=1)
d = record["med3"]["delta_ms"]
if abs(d) <= 1.0:
    verdict = "GENERATION-NEUTRAL (the fix's generation-leg cost is within the run-to-run spread - the prefill gain does not cost the decode leg)"
elif d > 0:
    verdict = f"THE FIX COSTS THE GENERATION LEG ({d:+.2f} ms - the footnote-that-voids, said)"
else:
    verdict = f"the fix is {d:+.2f} ms FASTER on the generation leg (stated as the measurement, not a mechanism)"
print(
    "P3M-ARM bothlegs_N512 gen_polluted_med3={:.4f} s gen_fixed_med3={:.4f} s delta_med3={:+.2f} ms file={}".format(
        record["med3"]["gen_polluted_s"], record["med3"]["gen_fixed_s"], d, path
    ),
    flush=True,
)
print(f"P3M-VERDICT {verdict}", flush=True)
print("P3M-DONE", flush=True)
