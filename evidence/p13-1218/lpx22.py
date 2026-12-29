#!/usr/bin/env python3
"""ROUND 22: ten uninstrumented application prompt calls in one process.

The counter offsets are for the accepted post-boundary libmlx.so md5
7f741814096164ab1883328c11882965. No warmup, dot export, serialized wrap,
or explicit cache clear is performed between reps.
"""

import ctypes
import hashlib
import os
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
os.chdir(REPO)
sys.path.insert(0, str(REPO / "harness"))

import mlx.core as mx
import run as R

# dequant_cache_counters layout in the accepted post-boundary wheel.
COUNTER_OFFSETS = {
    "hits": 0x7D769F8,
    "inserts": 0x7D76A10,
    "evictions": 0x7D76A28,
    "cache_peak": 0x7D76A50,
    "cap": 0x7D76A58,
    "effective_cap": 0x7D76B98,
}


def B(tag, msg):
    now = datetime.now(UTC)
    print(
        "B-%s %s ts=%s.%03d"  # noqa: UP031
        % (tag, msg, now.strftime("%H:%M:%S"), now.microsecond // 1000),
        flush=True,
    )


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_stream(tokens):
    return hashlib.sha256(" ".join(map(str, tokens)).encode()).hexdigest()[:16]


def so_base():
    for line in open("/proc/self/maps"):  # noqa: SIM115
        if "libmlx.so" in line:
            return int(line.split()[0].split("-")[0], 16)
    raise RuntimeError("libmlx.so not in /proc/self/maps")


BASE = so_base()


def counter(name):
    return ctypes.c_uint64.from_address(BASE + COUNTER_OFFSETS[name]).value


def snapshot():
    return {name: counter(name) for name in COUNTER_OFFSETS}


model_src = sys.argv[1]
os.environ.pop("MLX_ROCM_LAST_POS_DEBUG", None)
os.environ.pop("MLX_ROCM_LAST_POS_LOGITS", None)
model, tok, md = R.load_engine(model_src)
text = (REPO / "harness/battery/identity_prompt.txt").read_text()
ids = R.encode(tok, text, chat=True)
so_path = Path(mx.__file__).resolve().parent / "lib" / "libmlx.so"
B(
    "L22-ENV",
    f"venv={sys.prefix} so_md5={md5_file(so_path)} wheel={md} model={model_src} counter_layout=post-6312ad6 offsets={COUNTER_OFFSETS}",
)
B("L22-PROMPT", "prefill_tokens=%d reps=10 cold_excluded=1" % len(ids))  # noqa: UP031

records = []
died = []
for rep in range(10):
    before = snapshot()
    active_before = mx.get_active_memory()
    t0 = time.perf_counter()
    try:
        tokens = R.identity_run(model, tok, ids, 1)
    except Exception as e:  # noqa: BLE001
        wall = time.perf_counter() - t0
        after = snapshot()
        active_after = mx.get_active_memory()
        died.append(rep)
        B(
            "L22-REP-DIED",
            "rep=%d cold=%s wall_ms=%.2f hits=%d inserts=%d evictions=%d cache_peak=%d cap=%d max_bytes_effective=%d active_before_bytes=%d active_after_bytes=%d error=%s"  # noqa: UP031
            % (
                rep,
                rep == 0,
                wall * 1000,
                after["hits"] - before["hits"],
                after["inserts"] - before["inserts"],
                after["evictions"] - before["evictions"],
                after["cache_peak"],
                after["effective_cap"],
                after["cap"],
                active_before,
                active_after,
                str(e).replace("\n", " ")[:300],
            ),
        )
        continue
    wall = time.perf_counter() - t0
    after = snapshot()
    active_after = mx.get_active_memory()
    rec = {
        "rep": rep,
        "cold": rep == 0,
        "wall": wall,
        "hits": after["hits"] - before["hits"],
        "inserts": after["inserts"] - before["inserts"],
        "evictions": after["evictions"] - before["evictions"],
        "hits_total": after["hits"],
        "inserts_total": after["inserts"],
        "evictions_total": after["evictions"],
        "cache_peak": after["cache_peak"],
        "cap": after["effective_cap"],
        "max_bytes_effective": after["cap"],
        "active_before": active_before,
        "active_after": active_after,
        "stream_sha": sha_stream(tokens),
    }
    records.append(rec)
    B(
        "L22-REP",
        "rep=%d cold=%s wall_ms=%.2f hits=%d inserts=%d evictions=%d hits_total=%d inserts_total=%d evictions_total=%d cache_peak=%d cap=%d max_bytes_effective=%d active_before_bytes=%d active_after_bytes=%d active_delta_bytes=%d stream_sha=%s"  # noqa: UP031
        % (
            rep,
            rec["cold"],
            wall * 1000,
            rec["hits"],
            rec["inserts"],
            rec["evictions"],
            rec["hits_total"],
            rec["inserts_total"],
            rec["evictions_total"],
            rec["cache_peak"],
            rec["cap"],
            rec["max_bytes_effective"],
            active_before,
            active_after,
            active_after - active_before,
            rec["stream_sha"],
        ),
    )

steady = [r for r in records if not r["cold"]]
if steady:
    walls = [r["wall"] for r in steady]
    med = statistics.median(walls)
    spread = max(walls) - min(walls)
    B(
        "L22-STEADY",
        "n=%d median_ms=%.2f min_ms=%.2f max_ms=%.2f spread_ms=%.2f (rep 0 cold excluded)"  # noqa: UP031
        % (
            len(steady),
            med * 1000,
            min(walls) * 1000,
            max(walls) * 1000,
            spread * 1000,
        ),
    )
else:
    med = spread = 0.0
    B("L22-STEADY", "n=0 - no steady-state rep survived")

counter_layout_valid = bool(records) and any(r["cap"] > 0 for r in records)
B(
    "L22-COUNTER-CHECK",
    "layout_valid=%s reps_with_cap=%d/%d final_cap=%d"  # noqa: UP031
    % (
        counter_layout_valid,
        sum(r["cap"] > 0 for r in records),
        len(records),
        records[-1]["cap"] if records else 0,
    ),
)

if died or not steady:
    B("L22-READ", "INCOMPLETE")
else:
    churned = [r for r in steady if r["evictions"] > 0]
    nonchurned = [r for r in steady if r["evictions"] == 0]
    eviction_states = {r["evictions"] for r in steady}
    uniform_churn = len({r["evictions"] for r in records}) == 1
    read = None
    if churned and nonchurned:
        churn_med = statistics.median([r["wall"] for r in churned])
        clean_med = statistics.median([r["wall"] for r in nonchurned])
        if (churn_med - clean_med) >= 0.020:
            read = "DEQUANT_CACHE_CAPACITY_EVICTION_POLICY_TARGET"
            B(
                "L22-READ-DETAIL",
                "churned_n=%d nonchurned_n=%d churn_median_ms=%.2f clean_median_ms=%.2f difference_ms=%.2f"  # noqa: UP031
                % (
                    len(churned),
                    len(nonchurned),
                    churn_med * 1000,
                    clean_med * 1000,
                    (churn_med - clean_med) * 1000,
                ),
            )
    if read is None and spread <= 0.010 and len(eviction_states) > 1:
        read = "CROSS_SESSION_SPREAD_ELSEWHERE"
    if read is None and uniform_churn:
        read = "PASS_STRUCTURE_DIFFERENT"
    if read is None:
        read = "NO_PRE_REGISTERED_BRANCH"
    B(
        "L22-READ",
        "{} cache_state=evictions_per_rep={}".format(
            read, [r["evictions"] for r in steady]
        ),
    )

run_rc = 0 if not died and counter_layout_valid else 1
B(
    "L22-DONE",
    "run_rc=%d died=%s counter_layout_valid=%s" % (run_rc, died, counter_layout_valid),  # noqa: UP031
)
sys.exit(run_rc)
