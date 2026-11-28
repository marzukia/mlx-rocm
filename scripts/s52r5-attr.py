#!/usr/bin/env python3
# S5-2 run 5: mechanism attribution for the stock-arm device syncs.
# Parses the extended hostprobe log (mech.stock.host) and answers:
# at each slow hipDeviceSynchronize, is the default stream pending?
# how many of the tracked (created) streams are pending? what is the
# most recent per-chunk copy (hipMemcpyAsync) stream and its
# hipStreamSynchronize state before the sync?
import sys

path = sys.argv[1]
lines = open(path, "rb").read().decode("utf-8", "replace").splitlines()

recs = []  # (ts, kind, fields)
for ln in lines:
    p = ln.split("|")
    if len(p) < 7:
        continue
    try:
        ts = int(p[0])
    except ValueError:
        continue
    recs.append((ts, p[1], p))

# the dqs lines
dqs = [r for r in recs if r[1] == "dqs"]
mcpa = [r for r in recs if r[1] == "hipMemcpyAsync"]
ssync = [r for r in recs if r[1] == "hipStreamSynchronize"]
msync = [r for r in recs if r[1] == "hipDeviceSynchronize"]
malloc = [r for r in recs if r[1] == "hipHostMalloc"]

print(f"total dqs lines: {len(dqs)}")
print(f"total mcpasync: {len(mcpa)}  sstreamsync: {len(ssync)}  devsync: {len(msync)}  hostmalloc: {len(malloc)}")

# step boundaries from the log (c7run per-step lines) — approximate by the
# first and last dqs; the steady window = after the first 100*avg step.
# instead: use the 408-reads-per-step structure: count dqs per ~2.7s window.
if dqs:
    t0, t1 = dqs[0][0], dqs[-1][0]
    span_s = (t1 - t0) / 1e9
    print(f"dqs span: {span_s:.1f}s  avg per s: {len(dqs)/max(span_s,1e-9):.1f}")

# duration histogram of dqs
d = sorted(int(r[2][5]) for r in dqs)
if d:
    print(f"devsync dur us: n={len(d)} min={min(d)} p50={d[len(d)//2]} p90={d[int(len(d)*0.9)]} max={max(d)} total={sum(d)/1e6:.1f}ms")

# slow syncs: dur > 100us
slow = [r for r in dqs if int(r[2][5]) > 100]
fast = [r for r in dqs if int(r[2][5]) <= 100]
print(f"slow(>100us): {len(slow)}  fast: {len(fast)}")
if slow:
    sd = sorted(int(r[2][5]) for r in slow)
    print(f"slow dur us: min={sd[0]} p50={sd[len(sd)//2]} max={sd[-1]} total={sum(sd)/1e6:.1f}ms")

# for slow syncs: default state and pending count distribution
from collections import Counter
dc = Counter((r[2][2], int(r[2][3])) for r in slow)
print("slow (default_state, n_pending) counts (top 10):")
for k, v in dc.most_common(10):
    print(f"  default={k[0]} pending={k[1]}: {v}")
fc = Counter((r[2][2], int(r[2][3])) for r in fast)
print("fast (default_state, n_pending) counts (top 5):")
for k, v in fc.most_common(5):
    print(f"  default={k[0]} pending={k[1]}: {v}")

# the most recent async copy stream before a slow sync
mcpa_idx = 0
n_with_recent_copy = 0
recent_stream_ids = Counter()
for r in slow:
    ts = r[0]
    # binary search the last mcpa before ts
    lo, hi = 0, len(mcpa)
    while lo < hi:
        mid = (lo + hi) // 2
        if mcpa[mid][0] <= ts:
            lo = mid + 1
        else:
            hi = mid
    if lo > 0:
        prev = mcpa[lo - 1]
        gap = ts - prev[0]
        if gap < 2_000_000:  # within 2ms
            n_with_recent_copy += 1
            recent_stream_ids[prev[6]] += 1
if slow:
    print(f"slow syncs with an async copy <2ms before: {n_with_recent_copy}/{len(slow)}")
    print("distinct async-copy stream ids seen before slow syncs:", len(recent_stream_ids))
    print("top streams:", recent_stream_ids.most_common(5))
