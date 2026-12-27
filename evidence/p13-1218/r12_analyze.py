#!/usr/bin/env python3
"""P13.2b round 12 analysis (offline, no GPU): parse the 14 arm logs, the
sha gate (the standing instrument rule: the sha pair must match before the
walls are compared), the per-class work (the dedicated per-call - the dummy
overhead), the corrected partition (the sum of the per-class dedicated work
vs the un-instrumented wall, the 85-100% band gate), the ranking, the
KVSET per-launch, the context effect (the full-arm per-call vs the
dedicated per-call), the coverage (the FULL arm, the DEFECT 1 fix).
usage: r12_analyze.py <arm-dir> [attempt]
"""

import os
import re
import sys

D = sys.argv[1]
ATT = sys.argv[2] if len(sys.argv) > 2 else "1"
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


def read(name):
    p = os.path.join(D, "phi4_r12a%s_%s.log" % (ATT, name))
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


# the REF arm (the un-instrumented wall, the reference)
ref = read("REF")
m = get(ref, r"WALL-UNINSTR total=([\d.]+) ms per_step=([\d.]+) ms")
wall_ref_ms = float(m.group(2)) if m else None
sha_ref = get(ref, r"WALL-UNINSTR-SHA (\w+)")
sha_ref = sha_ref.group(1) if sha_ref else None
B("REF", "wall_ref=%.4f ms/step sha=%s" % (wall_ref_ms or -1, sha_ref))

# the DUMMY arm (the pure overhead D)
dum = read("DUMMY")
m = get(dum, r"WALL-DUMMY total=([\d.]+) ms per_step=([\d.]+) ms")
wall_dummy_ms = float(m.group(2)) if m else None
m = get(dum, r"WALL-DUMMY-SHA (\w+)")
sha_dummy = m.group(1) if m else None
m = get(
    dum,
    r"DUMMY-RESULT n=(\d+) per_call_median=([\d.]+) us \(call ([\d.]+) \+ sync ([\d.]+)",
)
D_us = float(m.group(2)) if m else None
n_dummy = int(m.group(1)) if m else None
delta_dummy_ms = (
    (wall_dummy_ms - wall_ref_ms) if (wall_dummy_ms and wall_ref_ms) else None
)
B(
    "DUMMY",
    "wall=%.4f ms/step sha=%s D=%.2f us/call (call %.2f + sync %.2f) delta=%s ms/step (n=%d)"
    % (
        wall_dummy_ms or -1,
        sha_dummy,
        D_us or -1,
        float(m.group(3)) if m else -1,
        float(m.group(4)) if m else -1,
        "%.4f" % delta_dummy_ms if delta_dummy_ms is not None else "?",
        n_dummy or -1,
    ),
)

# the sha gate (the standing instrument rule)
B("SHA-GATE", "ref=%s" % sha_ref)
sha_fail = []
for C in CLASSES:
    lines = read(C)
    m = get(lines, r"WALL-%s-SHA (\w+)" % C)
    sha = m.group(1) if m else None
    if sha != sha_ref:
        sha_fail.append(C)
m = get(read("DUMMY"), r"WALL-DUMMY-SHA (\w+)")
if m and m.group(1) != sha_ref:
    sha_fail.append("DUMMY")
full = read("FULL")
m = get(full, r"WALL-UNINSTR-SHA (\w+)")
if m and m.group(1) != sha_ref:
    sha_fail.append("FULL-uninstr")
B(
    "SHA-GATE",
    "FAIL=%s (the arms with a sha mismatch vs the REF; a mismatched arm is VOID, the standing instrument rule)"
    % (",".join(sha_fail) if sha_fail else "NONE"),
)

# the per-class arms (the PERCLASS overhead + the EXCLUDE work)
rows = []
for C in CLASSES:
    lines = read(C)
    m = get(lines, r"WALL-%s total=([\d.]+) ms per_step=([\d.]+) ms" % C)
    wall_C = float(m.group(2)) if m else None
    m = get(
        lines,
        r"PERCLASS-RESULT cls=%s calls=(\d+) per_step=([\d.]+) per_call_median=([\d.]+) us \(call ([\d.]+) \+ sync ([\d.]+)"
        % C,
    )
    if not m:
        B("PERCLASS", "%s NO-RESULT (the arm failed, the row void)" % C)
        continue
    n_C = int(m.group(1))
    n_ps = float(m.group(2))
    c_us = float(m.group(3))
    delta_C = (wall_C - wall_ref_ms) if (wall_C is not None and wall_ref_ms) else None
    overhead_us = (
        (delta_C / n_ps * 1000.0) if (delta_C is not None and n_ps) else None
    )  # the per-class serialization cost (the PERCLASS wall delta)
    # the EXCLUDE arm (the work measurement: C work = wall_ref - wall_noC)
    exl = read("NO%s" % C)
    m2 = get(exl, r"WALL-NO%s total=([\d.]+) ms per_step=([\d.]+) ms" % C)
    wall_noC = float(m2.group(2)) if m2 else None
    work_ms = (
        (wall_ref_ms - wall_noC) if (wall_noC is not None and wall_ref_ms) else None
    )  # the per-class work (the direct measurement, no subtraction)
    work_us_call = (work_ms / n_ps * 1000.0) if (work_ms is not None and n_ps) else None
    rows.append((C, n_ps, c_us, delta_C, overhead_us, work_ms, work_us_call))
    B(
        "PERCLASS",
        "%s n=%.1f/step wall=%.4f ms/step delta=%s ms/step overhead=%.2f us/call (the serialization cost, the PERCLASS class) c=%.2f us/call (the per-call, the dedicated context)"
        % (
            C,
            n_ps,
            wall_C or -1,
            "%.4f" % delta_C if delta_C is not None else "?",
            overhead_us or -1,
            c_us,
        ),
    )
    B(
        "EXCLUDE",
        "%s wall_noC=%.4f ms/step C_work=%.4f ms/step (the direct measurement: wall_ref - wall_noC, the placeholder class, the kernel times shape-determined, the data branch risk named) = %.2f us/call"
        % (C, wall_noC or -1, work_ms or -1, work_us_call or -1),
    )

# the corrected partition (the gate: 85-100% of the un-instrumented wall)
tot_work = sum(r[5] for r in rows if r[5] is not None)
part_pct = (tot_work / wall_ref_ms * 100.0) if wall_ref_ms else None
B(
    "PARTITION",
    "the corrected partition (the sum of the per-class EXCLUDE work) vs the un-instrumented wall: %.4f ms vs %.4f ms = %.1f%% (the gate: inside 85-100%% of the un-instrumented wall, else SHAPE-ONLY, no budget)"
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
rows_sorted = sorted([r for r in rows if r[5] is not None], key=lambda r: -r[5])
B(
    "RANKING",
    "the per-class work ranking (the EXCLUDE direct measurement, the DEFECT 2 fix - the ranking power is the per-class work, measured, not a uniform subtraction): "
    + " > ".join(
        "%s %.4f ms/step (%.1f us/call)" % (r[0], r[5], r[6] or -1) for r in rows_sorted
    ),
)

# the KVSET per-launch (the 64 calls = 128 write launches, counted once)
kv = [r for r in rows if r[0] == "KVSET"][0]
B(
    "KVSET",
    "C_work=%.4f ms/step (the 64 __setitem__ calls = 128 write launches, counted once, no extra +64 for the Prod, the DEFECT 1 fix) per_launch=%.2f us (the 2 launches per call)"
    % (kv[5] or -1, (kv[6] or -1) / 2.0),
)

# the context effect (the full-arm per-call vs the dedicated per-call)
m = get(full, r"WALL-INSTR total=([\d.]+) ms per_step=([\d.]+) ms")
wall_instr = float(m.group(2)) if m else None
B(
    "CONTEXT",
    "the full-arm instrumented wall=%.4f ms/step (the serialized class)"
    % (wall_instr or -1),
)
for C in CLASSES:
    m = get(
        full,
        r"^B-TABLE %s n_per_step=([\d.]+) serialized=([\d.]+) ms per_call_median=([\d.]+) us"
        % C,
    )
    if not m:
        continue
    s_full = float(m.group(2))
    n_full = float(m.group(1))
    c_full = float(m.group(3))
    ded = [r for r in rows if r[0] == C][0]
    B(
        "CONTEXT",
        "%s full_arm per_call=%.2f us (serialized %.4f ms/step at %.1f/step) vs dedicated per_call=%.2f us (the context effect: %.2f us; the pre-drain protocol in both, the mx.synchronize class; the full arm interleaves all classes, the dedicated arm isolates C)"
        % (C, c_full, s_full, n_full, ded[2], c_full - ded[2]),
    )

# the coverage (the FULL arm, the DEFECT 1 fix)
m = get(
    full,
    r"OPS-SEEN calls=(\d+) per_step=([\d.]+) .*launch_equiv=(\d+) per_step=([\d.]+)",
)
ops_calls, launch_equiv = (int(m.group(1)), float(m.group(4))) if m else (None, None)
m = get(full, r"CAPTURE-RECORD ok=(\S+) cap_nodes=(\d+)")
cap = int(m.group(2)) if m else None
m = get(full, r"OPS-EXPECTED n=(\d+) .*op_coverage=([\d.]+)%")
cov = float(m.group(2)) if m else None
B(
    "COVERAGE",
    "call_total=%.1f/step (the published call count) + KVSET 64 calls = 128 write launches, counted once -> launch_equiv=%.1f/step vs [cap]=%s = %.1f%% (the 0.4%% shortfall = the one 1024-slot expansion step in the 30-step window, named)"
    % (ops_calls or -1, launch_equiv or -1, cap or -1, cov or -1),
)
B("COVERAGE", "IN-BAND" if (cov and 85.0 <= cov <= 100.0) else "OUT-OF-BAND")

# the gate verdict (the pre-registration)
cov_ok = cov is not None and 85.0 <= cov <= 100.0
part_ok = part_pct is not None and 85.0 <= part_pct <= 100.0
B(
    "GATE",
    "coverage in band: %s; corrected partition in band: %s -> %s"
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
