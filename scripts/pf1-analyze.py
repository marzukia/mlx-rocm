#!/usr/bin/env python3
"""PF-1 census analysis (local): the per-shape table, the class buckets, the
non-kernel residual, the top-5 consumers, the G1 faces, and the per-section
clock windows. Input: the box results dir (pf1-prof.json + logs + clocks.log +
battery.log). Output: a markdown fragment for the card + the summary JSON.

Yardsticks (named sources):
- Memory floor: L1-PRE sustained 579.3-586.7 GB/s (11-29, this card, cited).
  FLOOR_GBPS = 583.0 (median) is the % reference.
- FMA roofline: gfx1201 (Navi 48, 32 CU per the wheel bound line) bf16 peak,
  spec-anchored at 55.4 TFLOPS @ 2.4 GHz (9070 XT, same die/CU count), linear
  in clock: peak(sclk_GHz) = 23.083 * sclk_GHz TFLOPS. Cited at the section's
  MEASURED sustained sclk (WAVE-21 F2), never at a nominal.
- GEMM bytes/call: weight Q4_K gs64 packed N*K/2 + scales N*K/32 + biases N*K/32
  (bf16, 6 bytes per 64 elements x2) + x M*K*2 (bf16) + out M*N*2 (bf16).
"""

import json
import re
import statistics as st
import sys

R = sys.argv[1] if len(sys.argv) > 1 else "."
FLOOR_GBPS = 583.0
PEAK_PER_GHZ = 55.4 / 2.4  # TFLOPS per GHz (9070 XT spec 55.4 TFLOPS @ 2.4 GHz, same Navi 48 die)


def gf(s):
    return s * 1e-9


with open(f"{R}/pf1-prof.json") as f:
    prof = json.load(f)


def gemm_bytes(M, K, N):
    w = N * K / 2.0 + N * K / 32.0 * 2
    return w + M * K * 2.0 + M * N * 2.0


def parse_prefill_face(logfile, want="round1"):
    """The T3298-PREFILL faces: prewarm + measured rounds (in order)."""
    faces = []
    with open(logfile, errors="replace") as f:
        for line in f:
            m = re.search(r"T3298-PREFILL chunked=(\d) ([\d.]+)s pp=([\d.]+) t/s", line)
            if m:
                faces.append(float(m.group(3)))
    return faces


with open(f"{R}/battery.log", errors="replace") as f:
    battery = f.read()


def section_epoch(_):
    # battery.log lines: "... Z <msg> epoch=<e>"
    e = {}
    for line in battery.splitlines():
        mm = re.search(r"epoch=(\d+)", line)
        if not mm:
            continue
        ep = int(mm.group(1))
        for tag in (
            "S1-OFFICIAL-RECORD-START",
            "S1 rc=",
            "S2-INSTR-START",
            "S2 rc=",
            "S3-OFFICIAL-D89-START",
            "S3 rc=",
            "PLACE-PROBE-START",
            "PLACE-PROBE-DONE",
            "P0-CU-START",
        ):
            if tag in line:
                e[tag] = ep
    return e


epochs = section_epoch(None)

# battery card index from the placement probe (the G-MID delta)
bat_idx = None
with open(f"{R}/battery.log", errors="replace") as f:
    for line in f:
        if line.startswith("G-MID "):
            m = re.search(r"GPU\[(\d)\]", line)
            if m:
                bat_idx = int(m.group(1))
                break

# clock windows per section (the battery card's sclk/mclk)
clocks = []
with open(f"{R}/clocks.log", errors="replace") as f:
    for line in f:
        m = re.match(r"([\d.]+) 0 (\d+) (\d+) 1 (\d+) (\d+)", line)
        if m:
            clocks.append((float(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5))))


def window(tag_start, tag_end):
    t0 = epochs.get(tag_start)
    t1 = epochs.get(tag_end)
    if t0 is None or t1 is None:
        return None
    rows = [c for c in clocks if t0 <= c[0] <= t1]
    if not rows:
        return None
    # clocks tuple = (t, g0_s, g0_m, g1_s, g1_m)
    s = [c[1 + 2 * bat_idx] for c in rows] if bat_idx is not None else []
    m = [c[2 + 2 * bat_idx] for c in rows] if bat_idx is not None else []

    def face(vals):
        if not vals:
            return "n/a"
        return f"min/med/max={min(vals)}/{int(st.median(vals))}/{max(vals)}MHz n={len(vals)}"

    return f"sclk {face(s)} | mclk {face(m)}"


out = {}
out["battery_card_rocm_smi_index"] = bat_idx
out["sections"] = {
    "S1_official_record": window("S1-OFFICIAL-RECORD-START", "S1 rc="),
    "S2_instr": window("S2-INSTR-START", "S2 rc="),
    "S3_official_d89": window("S3-OFFICIAL-D89-START", "S3 rc="),
}

# G1 faces
s1 = parse_prefill_face(f"{R}/official.log")
s3 = parse_prefill_face(f"{R}/official-d89.log")
s2 = parse_prefill_face(f"{R}/instr.log")
out["faces"] = {"S1_record": s1, "S2_instr": s2, "S3_d89": s3}
# the canary face = the measured rounds of S1 (drop the prewarm = first)
canary = s1[1:] if len(s1) > 1 else s1
out["g1_canary_face"] = canary

# the roofline reference clock: the S2 census section's compute-window median sclk
# (the WAVE-21 F2 rule: roofline % cited at the MEASURED sustained sclk, not nominal)
s2_rows = [
    c
    for c in clocks
    if epochs.get("S2-INSTR-START") and epochs.get("S2 rc=") and epochs["S2-INSTR-START"] <= c[0] <= epochs["S2 rc="]
]
s2_comp = [c[1 + 2 * bat_idx] for c in s2_rows if c[1 + 2 * bat_idx] > 500] if bat_idx is not None else []
ROOF_SCLK_GHZ = (st.median(s2_comp) / 1e3) if s2_comp else 3.1
out["roof_sclk_ghz"] = ROOF_SCLK_GHZ

# per-shape table (the prefill window: prefill scope + the init-scope lm_head)
shapes = []
for key, (ms, n) in prof["gemm_shape"].items():
    scope, M, K, N = key.split("|")
    if scope not in ("prefill", "init"):
        continue
    M, K, N = int(M), int(K), int(N)
    if M != 512:  # the prefill pass shapes only
        continue
    per_call = ms / n
    b = gemm_bytes(M, K, N)
    gbs = gf(b) / (per_call / 1e3)
    flops = 2.0 * M * K * N * n  # per pass
    pass_ms = ms
    shapes.append(
        {
            "shape": f"{M}|{K}|{N}",
            "scope": scope,
            "n": n,
            "ms_pass": pass_ms,
            "ms_call": per_call,
            "GBps": gbs,
            "floor_pct": gbs / FLOOR_GBPS * 100,
            "TFLOPS_pass": flops / 1e12 / (pass_ms / 1e3),
            "bytes_pass_GB": b * n / 1e9,
        }
    )
shapes.sort(key=lambda s: -s["ms_pass"])
out["shapes"] = shapes

# class buckets (the prefill window) + non-kernel residual
cls = {}
for key, (ms, _) in prof["class"].items():
    scope, c = key.split("|")
    if scope == "prefill":
        cls[c] = cls.get(c, 0) + ms
lmhead = 0.0
for key in prof["gemm_shape"]:
    if key.split("|")[0] == "init" and "248320" in key:
        lmhead += prof["gemm_shape"][key][0]
kernel_sum = sum(cls.values()) + lmhead
# the round-1 prefill wall = the last measured face in the instr log
prefill_wall = s2[-1] if s2 else None
prefill_wall_s = prefill_wall and 4096.0 / prefill_wall
resid = (prefill_wall_s * 1e3) - kernel_sum if prefill_wall_s else None
out["classes_prefill_ms"] = cls
out["lmhead_ms"] = lmhead
out["kernel_sum_ms"] = kernel_sum
out["prefill_wall_ms_instr"] = prefill_wall_s * 1e3 if prefill_wall_s else None
out["nonkernel_resid_ms"] = resid
out["nonkernel_resid_pct"] = (resid / (prefill_wall_s * 1e3) * 100) if (resid and prefill_wall_s) else None

# the S1 (record wheel, uninstrumented) prefill wall for the % of wall table
rec_wall_s = 4096.0 / canary[0] if canary else None
out["record_prefill_wall_ms"] = rec_wall_s * 1e3 if rec_wall_s else None

# dispatch tables
for arm in ("s1", "s2", "s3"):
    try:
        with open(f"{R}/dispatch-{arm}.txt") as f:
            out[f"dispatch_{arm}"] = f.read().strip().splitlines()
    except FileNotFoundError:
        out[f"dispatch_{arm}"] = []

with open(f"{R}/pf1-analysis.json", "w") as f:
    json.dump(out, f, indent=1)

# markdown fragment
lines = []
lines.append(f"| shape (M,K,N) | calls | ms/pass | ms/call | GB/s | %floor | TFLOPS | roof% @{ROOF_SCLK_GHZ:.3f}GHz |")
for s in shapes:
    roof = s["TFLOPS_pass"] / (PEAK_PER_GHZ * ROOF_SCLK_GHZ) * 100
    lines.append(
        f"| {s['shape']} ({s['scope']}) | {s['n']} | {s['ms_pass']:.1f} | {s['ms_call']:.3f} "
        f"| {s['GBps']:.1f} | {s['floor_pct']:.1f} | {s['TFLOPS_pass']:.1f} | {roof:.1f} |"
    )
lines.append("")
lines.append(
    f"kernel sum (prefill classes + lm_head) = {kernel_sum:.1f} ms; INSTR prefill wall = "
    f"{prefill_wall_s * 1e3 if prefill_wall_s else float('nan'):.1f} ms; "
    f"non-kernel residual = {resid if resid is not None else float('nan'):.1f} ms "
    f"({resid / (prefill_wall_s * 1e3) * 100 if resid is not None and prefill_wall_s else float('nan'):.1f}%) "
    "[upper bound, incl. instrumentation syncs]"
)
print("\n".join(lines))
print(f"JSON -> {R}/pf1-analysis.json")
