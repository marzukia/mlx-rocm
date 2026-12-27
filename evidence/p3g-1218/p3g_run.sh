#!/bin/bash
# P3g (cloudy 12-18, the onset-resolution + the device-wide-wait
# discriminator, 1 run, ~2-3 min): arms N = 2, 4, 8 (the onset
# resolution: P3f showed the cost arrives fast - 1 to 8 steps = +14.5
# ms - and saturates; N=2/4 resolve where it turns on), EACH in two
# variants: (i) exactly as P3f (3x [instrumented; full(N); region]),
# (ii) the same with a DEVICE-WIDE WAIT (mx.synchronize() - the
# wheel's top-level device sync, named in the log; the P3b drain was
# the stream-scoped mx.eval() on the generation stream, which only
# waits for work enqueued on that stream) between the prior work and
# the region measure. med3 per arm per variant; one result file per
# arm (6 files: <variant>_N<n>.json); ONE OUTPUT DIRECTORY PER
# ATTEMPT (the clobber finding: the r1 crash log was overwritten by r2
# reusing /tmp/p3c - the launcher's OUT is per-attempt: /tmp/p3g_a1,
# /tmp/p3g_a2, ...; ATTEMPT env var, default 1). THE AUDIT'S FREE
# ADDITION: the per-measure memory probes (mx.get_active_memory /
# get_peak_memory / get_cache_memory) in the arm jsons + the
# [gemm-decide] line count per measure (the P3G-MEASURE-START/END
# markers in the log, the post-run count between the markers written
# to the arm jsons' gemm_decide_counts field + the summary file) +
# the wheel's OWN atexit dumps ([qmm-dcache-stats] + [rocm-alloc-
# stats]) as the counters, the P1B bank's dump the baseline (the
# per-measure dcache/alloc counters are the memory probes - the
# atexit dumps are the only in-process counters the wheel exposes,
# stated). THE PRE-REGISTERED READ (cloudy, no third branch): (a)
# the device-wide wait returns the region to baseline (~149-152) at
# EVERY N -> the cost is QUEUED work after all, P3b's drain was
# vacuous, the graded prefill number is contaminated by prior decode
# work, the fix is a correct drain in the harness, and the
# consequence is the 7-face board re-measured on the fixed protocol
# with BOTH numbers to the operator; (b) the wait does NOT restore
# baseline -> the cost is state carried across calls, and the next
# discriminator is a fresh-model-instance arm in the same process
# (clean instance = the state is per-instance) - that design comes
# before it runs. DRY=1 prints the resolved command lines + the
# digests it will stamp (the C15 pre-flight), no GPU. One run, phi4,
# ~2-3 min, the db23de31 build (the c2b venv), nohup so a dropped ssh
# cannot stall it.
set -u
VENV=${VENV-$HOME/.venvs/mlx-rocm-c2b/bin/python}
SCRIPT=${SCRIPT-$HOME/mlx-rocm/harness/p3g_onset.py}
ATTEMPT=${ATTEMPT-1}
OUT=${OUT-/tmp/p3g_a$ATTEMPT}
[ -n "$VENV" ] || { echo "P3G-ABORT VENV empty"; exit 1; }
[ -n "$SCRIPT" ] || { echo "P3G-ABORT SCRIPT empty"; exit 1; }
[ -n "$OUT" ] || { echo "P3G-ABORT OUT empty"; exit 1; }
if [ -d "$OUT" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "P3G-ABORT OUT exists (the clobber guard: one output dir per attempt - set FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
cd "$HOME/mlx-rocm"
# the wheel + libmlx digest from ONE place (the venv path - no `import
# mlx` from the CWD: the repo mlx/ namespace dir shadows the venv
# package, the P3c-r1 provenance hole)
VENVDIR=$(dirname "$(dirname "$VENV")")
LIB="$VENVDIR/lib/python3.14/site-packages/mlx/lib/libmlx.so"
if [ "${DRY:-0}" = "1" ]; then
    echo "P3G-DRY venv=$VENV"
    echo "P3G-DRY script=$SCRIPT"
    echo "P3G-DRY out=$OUT (attempt $ATTEMPT)"
    echo "P3G-DRY script_md5=$(md5sum "$SCRIPT" | cut -d" " -f1)"
    "$VENV" -c "import importlib.metadata as m; print('P3G-DRY wheel', m.version('mlx'))"
    md5sum "$LIB" | awk '{print "P3G-DRY libmlx_md5", $1}'
    echo "P3G-DRY resolved: P3G_OUT=$OUT $VENV $SCRIPT > $OUT/p3g.out 2>&1"
    exit 0
fi
mkdir -p "$OUT"
echo "P3G-START $(date -u +%H:%M:%S) script_md5=$(md5sum "$SCRIPT" | cut -d" " -f1) attempt=$ATTEMPT"
"$VENV" -c "import importlib.metadata as m; print('P3G-BASEWHEEL', m.version('mlx'))"
md5sum "$LIB" | awk '{print "P3G-LIBMD5", $1}'
P3G_OUT="$OUT" "$VENV" "$SCRIPT" > "$OUT/p3g.out" 2>&1
echo "P3G-RC rc=$?"
# the audit's free addition: the [gemm-decide] line count per measure
# (between the P3G-MEASURE-START/END markers in the log)
"$VENV" - "$OUT" <<'PYEOF'
import json, os, re, sys
out = sys.argv[1]
log = open(os.path.join(out, "p3g.out")).read().splitlines()
counts = {}
cur = None
for ln in log:
    m = re.match(r"P3G-MEASURE-START (\S+) N=(\d+) i=(\d+)", ln)
    if m:
        cur = (m.group(1), int(m.group(2)), int(m.group(3)))
        counts[cur] = 0
        continue
    if ln.startswith("P3G-MEASURE-END"):
        cur = None
        continue
    if cur and "[gemm-decide]" in ln:
        counts[cur] += 1
for (variant, n, i), c in sorted(counts.items(), key=lambda kv: (kv[0][1], kv[0][0], kv[0][2])):
    path = os.path.join(out, "%s_N%d.json" % (variant, n))
    if os.path.exists(path):
        rec = json.load(open(path))
        rec.setdefault("gemm_decide_counts", {})[str(i)] = c
        json.dump(rec, open(path, "w"), indent=1)
    print("P3G-GEMLINE %s N=%d i=%d gemm_decide=%d" % (variant, n, i, c), flush=True)
with open(os.path.join(out, "p3g_gemdecide_counts.txt"), "w") as f:
    for (variant, n, i), c in sorted(counts.items(), key=lambda kv: (kv[0][1], kv[0][0], kv[0][2])):
        f.write("%s N=%d i=%d gemm_decide=%d\n" % (variant, n, i, c))
PYEOF
grep -E "P3G-ARM |P3G-RC" "$OUT/p3g.out" | head -20
echo "P3G-DONE $(date -u +%H:%M:%S)"
