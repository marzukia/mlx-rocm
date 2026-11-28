#!/usr/bin/env python3
# S5-2 RUN 4 STEP 2: the per-step host-chunk attribution.
#
# Inputs per leg (the session outdir):
#   <tag>.bnd   — c7run-r4 boundary lines "i tb_iter tb_s0 tb_e"
#                 (CLOCK_MONOTONIC ns; the DECODE-START marker line)
#   <tag>.host  — the hostprobe shim log
#                 "ts|name|kind|nbytes|rc|dur_ns|extra|nested"
#   <tag>.log   — the c7run log (wall / md5 / margins cross-check)
#   <tag>.clock — the 15 s --showclocks + --showperf cadence
#
# Per-step chunks (the flush vs the H2D copy SEPARATED):
#   wall        = tb_e - tb_s0 (the record wall, perf_counter-equivalent)
#   gap         = tb_s0[i+1] - tb_e[i] (eval-end -> next-step-start;
#                 carries the logits-row D2H readback)
#   h2d_sync    = blocking hipMemcpy H2D (count / bytes / duration — the
#                 duration IS the transfer, the small-copy flush path)
#   h2d_async   = hipMemcpyAsync H2D-or-DD (count / bytes; the per-100 MB-chunk
#                 flush; the kind is run-dependent H2D/D2D = the is_managed
#                 state of the buffer, same code path)
#                 flush path; the transfer time is the matching same-
#                 stream hipStreamSynchronize — attributed below)
#   sync_other  = the stream/device sync duration NOT attributed to a
#                 preceding same-stream H2D async (the eval/worker syncs)
#   host_total  = h2d_sync.dur + h2d_async_attr.dur + sync_other.dur
#                 (the in-wall GPU-facing host time, per step)
#
# Nested shim lines (async/sync inside a blocking hipMemcpy — the
# runtime may implement the blocking copy that way) are excluded from
# the totals (the outer duration covers them).
import argparse
import glob
import os
import re
import sys

import numpy as np

SCLK_RE = re.compile(r"GPU\[(\d)\].*?(\d+)\s*MHz", re.I)


def load_bnd(path):
    steps = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if not p or p[0] == "DECODE-START":
                continue
            i, it0, s0, e = (int(x) for x in p[:4])
            steps.append((i, it0, s0, e))
    steps.sort()
    return steps


def load_host(path):
    ev = []
    with open(path) as f:
        for line in f:
            p = line.split("|")
            if len(p) != 8 or p[1] == "HP-START":
                continue
            ts, name, kind, n, rc, dur, extra, nested = p
            ev.append((int(ts), name, kind, int(n), int(rc), int(dur), extra,
                      int(nested)))
    ev.sort(key=lambda x: x[0])
    return ev


def step_chunks(steps, ev):
    """Per-step host chunks. Returns a list of dicts (per step)."""
    out = []
    # index events by time for the window scans (the windows are ordered)
    import bisect
    ts_all = [e[0] for e in ev]
    for j, (i, it0, s0, e) in enumerate(steps):
        g_end = steps[j + 1][2] if j + 1 < len(steps) else None
        lo = bisect.bisect_left(ts_all, s0)
        hi = bisect.bisect_left(ts_all, e + 1)
        in_step = ev[lo:hi]
        # the async->sync attribution: per stream, a sync is attributed
        # to the H2D transfer if a same-stream H2D async sits between
        # it and the previous attributed sync
        attr_sync = 0
        last_sync = {}
        for ts, name, kind, n, rc, dur, extra, nested in in_step:
            if nested:
                continue
            if name in ("hipStreamSynchronize", "hipDeviceSynchronize"):
                key = extra
                prior = last_sync.get(key, -1)
                has_async = any(
                    x[1] == "hipMemcpyAsync" and x[2] in ("H2D", "DD") and
                    (x[7] == 0) and x[6] == key and prior < x[0] < ts
                    for x in in_step)
                if has_async:
                    attr_sync += dur
                last_sync[key] = ts
        c = dict(
            idx=i,
            wall_ms=(e - s0) / 1e6,
            h2d_sync_n=0, h2d_sync_b=0, h2d_sync_ms=0.0,
            h2d_async_n=0, h2d_async_b=0,
            h2d_async_attr_ms=attr_sync / 1e6,
            sync_n=0, sync_ms=0.0,
            d2h_b=0,
        )
        for ts, name, kind, n, rc, dur, extra, nested in in_step:
            if nested:
                continue
            if name == "hipMemcpy" and kind == "H2D":
                c["h2d_sync_n"] += 1
                c["h2d_sync_b"] += n
                c["h2d_sync_ms"] += dur / 1e6
            elif name == "hipMemcpyAsync" and kind in ("H2D", "DD"):
                # the flush class: the dirty-shadow flush is 21x100 MB
                # chunked per fresh stream; the kind is run-dependent
                # (hipMemcpyHostToDevice when the buffer is not managed,
                # hipMemcpyDeviceToDevice when it is unified/managed —
                # observed both on the stock wheel, same code path)
                c["h2d_async_n"] += 1
                c["h2d_async_b"] += n
            elif name in ("hipStreamSynchronize", "hipDeviceSynchronize"):
                c["sync_n"] += 1
                c["sync_ms"] += dur / 1e6
            elif kind == "D2H" and name in ("hipMemcpy", "hipMemcpyAsync"):
                c["d2h_b"] += n
        c["sync_other_ms"] = c["sync_ms"] - c["h2d_async_attr_ms"]
        c["h2d_ms"] = c["h2d_sync_ms"] + c["h2d_async_attr_ms"]
        c["host_total_ms"] = c["h2d_ms"] + c["sync_other_ms"]
        if g_end is not None:
            g_lo = bisect.bisect_left(ts_all, e + 1)
            g_hi = bisect.bisect_left(ts_all, g_end)
            g = ev[g_lo:g_hi]
            c["gap_ms"] = (g_end - e) / 1e6
            c["gap_d2h_b"] = sum(
                x[3] for x in g
                if x[7] == 0 and x[1] in ("hipMemcpy", "hipMemcpyAsync")
                and x[2] == "D2H")
            c["gap_h2d_b"] = sum(
                x[3] for x in g
                if x[7] == 0 and x[1] in ("hipMemcpy", "hipMemcpyAsync")
                and x[2] in ("H2D", "DD"))
            c["gap_sync_ms"] = sum(
                x[5] for x in g
                if x[7] == 0 and x[1] in
                ("hipStreamSynchronize", "hipDeviceSynchronize")) / 1e6
        else:
            c["gap_ms"] = float("nan")
            c["gap_d2h_b"] = 0
            c["gap_h2d_b"] = 0
            c["gap_sync_ms"] = 0.0
        out.append(c)
    return out


def summarize(chunks, sel):
    sel = [c for c in chunks if c["idx"] in sel]
    def s(key):
        v = [c[key] for c in sel if c.get(key) is not None
             and not (isinstance(c.get(key), float) and
                     np.isnan(c.get(key)))]
        if not v:
            return float("nan"), float("nan")
        return float(np.percentile(v, 50)), float(np.mean(v))
    res = {"n": len(sel)}
    for key in ("wall_ms", "gap_ms", "h2d_ms", "h2d_sync_ms",
                "h2d_async_attr_ms", "sync_other_ms", "host_total_ms",
                "gap_sync_ms"):
        res[key + "_p50"], res[key + "_mean"] = s(key)
    for key in ("h2d_sync_n", "h2d_async_n", "h2d_sync_b", "h2d_async_b",
                "sync_n", "d2h_b", "gap_d2h_b", "gap_h2d_b"):
        v = [c[key] for c in sel]
        res[key] = sum(v)
    return res


def clock_class(path):
    vals = []
    with open(path) as f:
        for line in f:
            for m in SCLK_RE.finditer(line):
                if m.group(1) == "0":
                    vals.append(int(m.group(2)))
    if not vals:
        return None
    n = len(vals)
    return dict(n=n, min=min(vals), max=max(vals),
                decode_min=min(vals[max(0, n // 3):]),
                decode_max=max(vals[max(0, n // 3):]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    legs = {
        "L1": ("L1-M64-STOCK", None),
        "L2": ("L2-M128-STOCK", None),
        "L2s": ("L2-M128-STOCK", ">=100"),
        "L3": ("L3-M64-SHADOW", None),
    }
    data = {}
    for k, (tag, sel) in legs.items():
        if k == "L2s":
            continue
        bnd = os.path.join(a.dir, tag + ".bnd")
        host = os.path.join(a.dir, tag + ".host")
        if not (os.path.exists(bnd) and os.path.exists(host)):
            print("MISSING %s (%s)" % (tag, "bnd" if not
                  os.path.exists(bnd) else "host"))
            continue
        steps = load_bnd(bnd)
        ev = load_host(host)
        ch = step_chunks(steps, ev)
        data[k] = (tag, ch)
    print("== per-arm host chunks (ms/step; p50 unless noted) ==")
    for k in ("L1", "L2", "L2s", "L3"):
        if k == "L2s":
            tag, _ = legs["L2s"]
            ch = data["L2"][1]
            sel = {c["idx"] for c in ch if c["idx"] >= 100}
        else:
            tag, ch = data[k]
            sel = {c["idx"] for c in ch}
        s = summarize(ch, sel)
        print(
            "%s n=%d wall_p50=%.1f gap_p50=%.1f h2d_p50=%.1f "
            "(sync %.1f / async-attr %.1f) sync_other_p50=%.1f "
            "host_total_p50=%.1f | h2d_sync_n=%d h2d_async_n=%d "
            "h2d_bytes=%d sync_n=%d d2h_bytes=%d gap_d2h_bytes=%d"
            % (k, s["n"], s["wall_ms_p50"], s["gap_ms_p50"], s["h2d_ms_p50"],
               s["h2d_sync_ms_p50"], s["h2d_async_attr_ms_p50"],
               s["sync_other_ms_p50"], s["host_total_ms_p50"],
               s["h2d_sync_n"], s["h2d_async_n"], s["h2d_sync_b"] +
               s["h2d_async_b"], s["sync_n"], s["d2h_b"], s["gap_d2h_b"]))
        ck = clock_class(os.path.join(a.dir, tag + ".clock"))
        if ck:
            print("  clock sclk n=%d min=%d max=%d decode_min=%d "
                  "decode_max=%d" % (ck["n"], ck["min"], ck["max"],
                                     ck["decode_min"], ck["decode_max"]))
    print("== GATE (a): the depth delta (L2 vs L1, p50 basis) ==")
    l1 = summarize(data["L1"][1], {c["idx"] for c in data["L1"][1]})
    l2a = summarize(data["L2"][1], {c["idx"] for c in data["L2"][1]})
    l2s = summarize(data["L2"][1], {c["idx"] for c in data["L2"][1]
                                   if c["idx"] >= 100})
    for label, l2 in (("L2 p50-all", l2a), ("L2 steady>=100", l2s)):
        for key in ("wall_ms_p50", "h2d_ms_p50", "sync_other_ms_p50",
                    "gap_ms_p50", "host_total_ms_p50"):
            d = l2[key] - l1[key]
            print("  %s d%-16s = %+.1f ms" % (label, key.replace("_p50", ""),
                                             d))
        rem = (l2["wall_ms_p50"] - l1["wall_ms_p50"]) - (
            l2["h2d_ms_p50"] - l1["h2d_ms_p50"]) - (
            l2["sync_other_ms_p50"] - l1["sync_other_ms_p50"])
        print("  %s remainder (wall - h2d - sync_other) = %+.1f ms"
              % (label, rem))
    print("== GATE (b): the stock-vs-shadow host cost (L1 vs L3, M64) ==")
    l3 = summarize(data["L3"][1], {c["idx"] for c in data["L3"][1]})
    for key in ("wall_ms_p50", "host_total_ms_p50", "h2d_ms_p50",
                "sync_other_ms_p50", "gap_ms_p50"):
        d = l1[key] - l3[key]
        pct = 100.0 * d / l1[key.replace("_p50", "") + "_p50"] \
            if key == "wall_ms_p50" else 100.0 * d / l1["wall_ms_p50"]
        print("  d%-16s = %+.1f ms  (%.1f%% of the stock wall; the 10%% "
              "threshold = %.1f ms)" % (key.replace("_p50", ""), d, pct,
                                       0.10 * l1["wall_ms_p50"]))


if __name__ == "__main__":
    main()
