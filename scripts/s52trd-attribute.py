#!/usr/bin/env python3
"""S5-2 RUN 3: the host-side per-bucket per-call GPU attributor (no GPU).

The S4(1) attribution method: join kernel rows (the SDK-injected rocprof
CSV, Start/End_Timestamp in ns of the CLOCK_MONOTONIC domain) to the
harness's per-call / per-layer wall-ns windows (time.monotonic(), the
same monotonic clock domain) by start timestamp. Innermost-window rule
(windows are nested: step > layer > call; the first window found walking
backward from the last window with t0 <= t is the innermost).

Per-bucket rollup (the 410-tensor census class, per S4(1)):
  ATTN_GEMM   the full-attention projection gemms (q/k/v/o of the
              16 attn layers of 0-63 + blk.64 FullLayer64) -- O(1)/step
  ATTN_COMP   the full-attention layer-level non-gemm region (the
              scaled_dot_product_attention over the growing KV cache,
              q/k rope + norms, residual) -- the O(depth) hypothesis
  GDN_GEMM    the GDN (linear-attention) projection gemms
              (in_proj_qkv/z, out_proj) -- O(1)/step
  GDN_COMP    the GDN layer-level non-gemm region (conv1d + the fused
              GDN step + the 2 small N=48 linears, the S4(1) small-N
              class) -- O(1)/step
  MLP_GEMM    the 3 mlp gemms per layer -- O(1)/step
  LMHEAD      the lm_head gemm (5120 x 248320) -- O(1)/step
  EMBED       the token-embedding gather -- O(1)/step
  UNATTR      the final norm, the argmax, and anything outside a window

Output: per-depth, per-bucket: n kernel rows, ms/step (mean over the
steady steps), per-call p50 (ms), share of the step wall (mean steady
wall -- the single percentage basis), the kernel-name mix. Steady = all
steps for M64 (WARMUP=100 > 64, the record convention), steps >= 100
for M128 (the record's warmup-excl class).

Usage: s52trd-attribute.py <tag> <win-file> <csv-file> <maxtok>
"""
import bisect
import csv
import json
import sys


def bucketize(lab):
    if lab == "U":
        return "UNATTR"
    kind, name = lab.split("|", 1)
    if kind == "S":
        return "STEP"
    if kind == "E":
        return "EMBED"
    if name == "LMHEAD":
        return "LMHEAD"
    if kind == "G" and name == "?":
        return "GEMM_OTHER"  # the unlabeled KQLinear calls (the MLP class
        # in the trd3c harness; labeled in the trd3d harness)
    base = name.split(".", 1)[0]
    role = name.split(".", 1)[1]
    if kind == "G":
        if role.startswith("gdn"):
            return "GDN_GEMM"
        if role.startswith("attn"):
            return "ATTN_GEMM"
        if role.startswith("mlp"):
            return "MLP_GEMM"
        return "GEMM_OTHER"
    # kind == "L": layer-level (non-gemm kernels inside the layer window)
    if role == "GDN":
        return "GDN_COMP"
    return "ATTN_COMP"


def main():
    tag, winf, csvf, maxtok = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    wallf = sys.argv[5] if len(sys.argv) > 5 else None
    WARMUP = 100
    wins = []
    with open(winf) as f:
        for line in f:
            p = line.split()
            if len(p) == 3:
                wins.append((float(p[0]), float(p[1]), p[2]))
    wins.sort(key=lambda w: w[0])
    t0s = [w[0] for w in wins]
    t1s = [w[1] for w in wins]

    # step windows (disjoint) for the step mapping
    swins = [(t0, t1) for (t0, t1, lab) in wins if lab.startswith("S|")]
    sw0 = [w[0] for w in swins]
    sw1 = [w[1] for w in swins]

    rows = []
    with open(csvf) as f:
        r = csv.reader(f)
        hdr = next(r)
        i_s = hdr.index("Start_Timestamp")
        i_e = hdr.index("End_Timestamp")
        i_n = hdr.index("Kernel_Name")
        for row in r:
            if len(row) <= i_e or row[0] != "KERNEL_DISPATCH":
                continue
            try:
                s = float(row[i_s]) / 1e9
                e = float(row[i_e]) / 1e9
            except ValueError:
                continue
            if e <= s:
                continue
            rows.append((s, (e - s) * 1000.0, row[i_n]))

    nsteps = 0
    for lab in wins:
        if lab[2].startswith("S|"):
            nsteps = max(nsteps, int(lab[2].split("|")[1]) + 1)
    steady = list(range(WARMUP, nsteps)) if nsteps > WARMUP else list(range(nsteps))

    # The .win file is in COMPLETION order, not start order (a layer
    # window row is written when the layer finishes, after its children's
    # rows, yet its t0 is the earliest) -- so a bisection over file-order
    # t0s is invalid. Build a proper containment tree per step and use
    # each window's exclusive span: segment list (start, end, lab) that
    # partitions [step.t0, step.t1] such that a kernel at time s lands
    # in the span of the innermost window containing s.
    seg_by_step = []
    for i in range(len(swins)):
        st0, st1 = swins[i]
        wl = [(st0, st1, "S|%d" % i)]
        for (a, b, lab) in wins:
            if lab.startswith("S|"):
                continue
            if a >= st0 - 1e-9 and b <= st1 + 1e-9:
                wl.append((a, b, lab))
        wl.sort(key=lambda w: (w[0], -w[1]))  # left-to-right sweep
        segs = []

        def emit(node):
            a, b, lab = node[0], node[1], node[2]
            cur = a
            for c in sorted(node[3], key=lambda x: x[0]):  # time-ascending
                segs.append((cur, c[0], lab))
                emit(c)
                cur = c[1]
            segs.append((cur, b, lab))

        stack = []
        roots = []
        for w in wl:
            node = [w[0], w[1], w[2], []]
            # pop windows that finished before this one started
            while stack and stack[-1][1] < w[0] + 1e-9:
                stack.pop()
            if stack:
                stack[-1][3].append(node)  # innermost active window = parent
            else:
                roots.append(node)
            stack.append(node)
        for r_ in roots:  # the S root (smallest t0, processed first)
            emit(r_)
        seg_by_step.append(segs)
    seg_start_by_step = [[g[0] for g in segs] for segs in seg_by_step]

    def window_of(step, s):
        segs = seg_by_step[step]
        jdx = bisect.bisect_right(seg_start_by_step[step], s + 1e-9) - 1
        if jdx >= 0 and segs[jdx][1] >= s - 1e-9:
            return segs[jdx][2]
        return "S|%d" % step  # a kernel inside the step but in no sub-window

    names = {}
    per_call = {}      # (lab, step) -> [ms, n]
    per_step_bucket = {}  # step -> {bucket -> ms}
    gap_ms = [0.0] * max(0, len(swins) - 1)  # one gap between each pair of steps
    gap_names = {}
    gap_tail = 0.0
    gap_tail_names = {}
    for s, dur, name in rows:
        names[name] = names.get(name, 0) + dur
        # step mapping
        jdx = bisect.bisect_right(sw0, s + 1e-9) - 1
        step = None
        while jdx >= 0:
            if sw1[jdx] >= s - 1e-9:
                step = jdx
                break
            jdx -= 1
        if step is None:
            # inter-step gap: gap index = the last step that ended before
            # s; the gap region is [step_gi end, step_gi+1 start). The
            # C1 kquant_file gemm executes outside the per-call eval
            # window and lands here (overlapping the inter-step host
            # time). gi == -1 -> prefill / load phase (skipped).
            gi = bisect.bisect_left(sw1, s - 1e-9) - 1
            if gi >= 0 and gi + 1 < len(swins):
                if s < sw0[gi + 1] + 1e-9:  # between step gi end and step gi+1 start
                    gap_ms[gi] += dur
                    gap_names[name] = gap_names.get(name, 0) + dur
                # else: unreachable (the step mapping would have caught it)
            elif gi >= 0:  # tail after the last step: the deferred-work region
                gap_tail += dur
                gap_tail_names[name] = gap_tail_names.get(name, 0) + dur
            continue  # prefill / load-phase / gap / tail kernel
        lab = window_of(step, s)
        per_call[(lab, step)] = [
            per_call.get((lab, step), [0.0, 0])[0] + dur,
            per_call.get((lab, step), [0, 0])[1] + 1,
        ]
        b = bucketize(lab)
        d = per_step_bucket.setdefault(step, {})
        d[b] = d.get(b, 0.0) + dur

    import numpy as np
    wall = None
    if wallf:
        wall = 1000.0 * np.asarray(np.load(wallf), dtype=np.float64)

    out = {
        "tag": tag, "maxtok": maxtok, "nsteps": nsteps,
        "steady": [steady[0], steady[-1] + 1] if steady else [],
        "n_kernels": len(rows),
        "kernel_mix_ms_top15": [
            {"name": k, "ms": round(v, 1)}
            for k, v in sorted(names.items(), key=lambda kv: -kv[1])[:15]
        ],
    }
    for cls, sel in (("all", list(range(nsteps))), ("steady", steady)):
        selset = set(sel)
        buckets = {}
        for step in sel:
            for b, ms in per_step_bucket.get(step, {}).items():
                d = buckets.setdefault(b, {"ms_sum": 0.0, "n": 0})
                d["ms_sum"] += ms
                d["n"] += 1
        per_call_cls = {}
        for (lab, step), (ms, n) in per_call.items():
            if step in selset:
                b = bucketize(lab)
                per_call_cls.setdefault(b, []).append(ms)
        wall_steps = [i for i in sel if per_step_bucket.get(i)]
        if wall is not None and wall_steps:
            ws = wall[wall_steps]
            out["wall_" + cls] = {
                "n": len(ws),
                "p50_ms": round(float(np.percentile(ws, 50)), 3),
                "mean_ms": round(float(ws.mean()), 3),
            }
        nb = max(1, len(wall_steps))
        for b in sorted(buckets):
            d = buckets[b]
            calls = per_call_cls.get(b, [])
            calls_sorted = sorted(calls)
            p50 = (calls_sorted[len(calls_sorted) // 2] if calls_sorted else None)
            d["ms_per_step_mean"] = round(d["ms_sum"] / nb, 3)
            d["per_call_p50_ms"] = (round(p50, 3) if p50 is not None else None)
            d["per_call_n"] = len(calls)
            d["share_of_attributed_gpu_pct"] = None  # filled below
        tot = sum(d["ms_sum"] for d in buckets.values())
        for d in buckets.values():
            d["share_of_attributed_gpu_pct"] = (
                round(100.0 * d["ms_sum"] / tot, 2) if tot > 0 else None)
            d.pop("ms_sum", None)
        if wall is not None and wall_steps:
            out["wall_" + cls]["gpu_share_of_wall_pct"] = round(
                100.0 * (tot / nb) / out["wall_" + cls]["mean_ms"], 2)
        out["buckets_" + cls] = buckets
    if gap_ms:
        out["gap"] = {
            "n_gaps": len(gap_ms),
            "ms_per_gap_mean": round(sum(gap_ms) / max(1, len(gap_ms)), 3),
            "ms_total": round(sum(gap_ms), 1),
            "top_kernels_ms": [
                {"name": k[:80], "ms": round(v, 1)}
                for k, v in sorted(gap_names.items(), key=lambda kv: -kv[1])[:8]
            ],
            "tail_ms": round(gap_tail, 1),
            "tail_top_kernels_ms": [
                {"name": k[:80], "ms": round(v, 1)}
                for k, v in sorted(gap_tail_names.items(), key=lambda kv: -kv[1])[:5]
            ],
        }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
