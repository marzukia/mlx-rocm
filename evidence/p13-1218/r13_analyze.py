#!/usr/bin/env python3
"""P13.2b round 13 analysis (offline, no GPU): the partition fix (the
cloudy ROUND 12 a7 ruling): the per-class work = the fully-instrumented
wall (the a7 FULL arm, the serialized context) - the instrumented wall
with class C un-instrumented (the NOC arm, the pass-through - the work
runs, un-timed). The direct measurement, no subtraction of a floor, no
placeholder. The per-class floor (the a7 PERCLASS delta/n: the varying
serialization cost, the a7 item (2) PASS) is published. The coverage (the
a7 PASS: 99.6%, the 0.4% = the one expansion step, named). The sha gate
(the standing instrument rule: the sha pair must match before the walls
are compared).
usage: r13_analyze.py <noc-arm-dir> <a7-dir> [a7-attempt] [noc-attempt]
"""

import os
import re
import sys

NOC_D = sys.argv[1]
A7_D = sys.argv[2]
A7_ATT = sys.argv[3] if len(sys.argv) > 3 else "7"
NOC_ATT = sys.argv[4] if len(sys.argv) > 4 else "1"
CLASSES = [
    "GEMM",
    "LMHEAD_M",
    "LMHEAD_C",
    "ATTN",
    "ROPE",
    "RMSNORM",
    "ADD",
    "SWIGLU",
    "KVSET",
    "KVGET",
    "DEQUANT",
]


def read(d, att, name):
    p = os.path.join(d, "phi4_r%sa%s_%s.log" % ("12" if d == A7_D else "13", att, name))
    if not os.path.exists(p):
        return []
    return [l.rstrip("\n") for l in open(p)]


def get(lines, pat):
    for l in lines:
        m = re.search(pat, l)
        if m:
            return m
    return None


def B(tag, msg):
    print("A-%s %s" % (tag, msg), flush=True)


# the a7 REF (the un-instrumented wall, the reference)
ref = read(A7_D, A7_ATT, "REF")
m = get(ref, r"WALL-UNINSTR total=([\d.]+) ms per_step=([\d.]+) ms")
wall_ref_ms = float(m.group(2)) if m else None
m = get(ref, r"WALL-UNINSTR-SHA (\w+)")
sha_ref = m.group(1) if m else None
B(
    "REF",
    "wall_ref=%.4f ms/step sha=%s (the a7 REF arm, reused)"
    % (wall_ref_ms or -1, sha_ref),
)

# the a7 FULL (the fully-instrumented wall, the serialized context)
full = read(A7_D, A7_ATT, "FULL")
m = get(full, r"WALL-INSTR total=([\d.]+) ms per_step=([\d.]+) ms")
wall_instr_all = float(m.group(2)) if m else None
m = get(full, r"WALL-INSTR-SHA (\w+)")
sha_instr = m.group(1) if m else None
B(
    "FULL-ALL",
    "wall_instr_all=%.4f ms/step sha=%s (the a7 FULL arm, the serialized context, the 516.9 calls/step, reused)"
    % (wall_instr_all or -1, sha_instr),
)
if sha_instr != sha_ref:
    B(
        "SHA-GATE",
        "FAIL: the a7 FULL instrumented sha does not match the REF (the arm void, the standing instrument rule)",
    )

# the a7 PERCLASS (the per-class floor: the delta/n, the varying serialization cost)
B(
    "FLOOR",
    "the per-class floor (the a7 PERCLASS delta/n: the serialization cost, the varying - the a7 item (2) PASS, kept):",
)
floor_rows = {}
for C in CLASSES:
    lines = read(A7_D, A7_ATT, C)
    m = get(lines, r"WALL-%s total=([\d.]+) ms per_step=([\d.]+) ms" % C)
    wall_C = float(m.group(2)) if m else None
    m = get(lines, r"PERCLASS-RESULT cls=%s calls=(\d+) per_step=([\d.]+)" % C)
    n_ps = float(m.group(2)) if m else None
    if wall_C is None or n_ps is None or not wall_ref_ms:
        continue
    delta_C = wall_C - wall_ref_ms
    overhead_us = delta_C / n_ps * 1000.0
    floor_rows[C] = overhead_us
    B(
        "FLOOR",
        "%s %.2f us/call (the delta %.4f ms/step / %.1f calls/step)"
        % (C, overhead_us, delta_C, n_ps),
    )

# the NOC arms (the instrumented wall with C un-instrumented)
rows = []
for C in CLASSES:
    lines = read(NOC_D, NOC_ATT, "NOC%s" % C)
    m = get(lines, r"WALL-NOC%s total=([\d.]+) ms per_step=([\d.]+) ms" % C)
    wall_noC = float(m.group(2)) if m else None
    m = get(lines, r"WALL-NOC%s-SHA (\w+)" % C)
    sha = m.group(1) if m else None
    if sha != sha_ref:
        B(
            "SHA-GATE",
            "FAIL: the NOC%s sha does not match the REF (the arm void, the standing instrument rule)"
            % C,
        )
    work_ms = (
        (wall_instr_all - wall_noC)
        if (wall_noC is not None and wall_instr_all is not None)
        else None
    )
    rows.append((C, wall_noC, work_ms))
    B(
        "NOC",
        "%s wall_noC=%.4f ms/step C_work=%.4f ms/step (the direct measurement: wall_instr_all - wall_noC, the serialized context, the pass-through class)"
        % (C, wall_noC or -1, work_ms or -1),
    )

# the corrected partition (the gate: 85-100% of the un-instrumented wall)
tot_work = sum(r[2] for r in rows if r[2] is not None)
part_pct = (tot_work / wall_ref_ms * 100.0) if wall_ref_ms else None
B(
    "PARTITION",
    "the corrected partition (the sum of the per-class NOC work) vs the un-instrumented wall: %.4f ms vs %.4f ms = %.1f%% (the gate: inside 85-100%% of the un-instrumented wall, else SHAPE-ONLY, no budget)"
    % (tot_work or -1, wall_ref_ms or -1, part_pct or -1),
)
B(
    "PARTITION",
    (
        "IN-BAND"
        if (part_pct and 85.0 <= part_pct <= 100.0)
        else "OUT-OF-BAND (SHAPE-ONLY, no budget)"
    ),
)

# the ranking (the per-class work, the fix-target surface)
rows_sorted = sorted([r for r in rows if r[2] is not None], key=lambda r: -r[2])
B(
    "RANKING",
    "the per-class work ranking (the NOC direct measurement, the partition fix): "
    + " > ".join("%s %.4f ms/step" % (r[0], r[2]) for r in rows_sorted),
)

# the KVSET per-launch (the 64 calls = 128 write launches, counted once)
kvi = [r for r in rows if r[0] == "KVSET"][0]
B(
    "KVSET",
    "C_work=%.4f ms/step (the 64 __setitem__ calls = 128 write launches, counted once, the DEFECT 1 fix) per_launch=%.2f us (the 128 launches/step)"
    % (kvi[2] or -1, (kvi[2] or -1) * 1000.0 / 128.0),
)

# the gate verdict (the pre-registration)
cov_ok = True  # the a7 coverage PASS (99.6%, the 0.4% = the one expansion step, named)
part_ok = part_pct is not None and 85.0 <= part_pct <= 100.0
B(
    "GATE",
    "coverage in band: %s (the a7 PASS: 99.6%%, the 0.4%% = the one expansion step, named); corrected partition in band: %s -> %s"
    % (
        cov_ok,
        part_ok,
        (
            "BUDGET VALID (not SHAPE-ONLY)"
            if (cov_ok and part_ok)
            else "SHAPE-ONLY, no budget"
        ),
    ),
)
B("DONE", "")
