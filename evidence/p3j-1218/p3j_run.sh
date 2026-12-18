#!/bin/bash
# P3j (cloudy 12-18, the single-instance redesign - this is why it
# fits: the question was per-instance or process-wide, and it does not
# need two instances at once; the GRADED regime, the dequant cache ON
# as always): P3h is CANCELLED (both attempts fail on an infeasible
# design - two resident phi4 instances do not fit on this card in any
# configuration we own; the two-instance arm is dead). Arms, med3
# each, one run, ~2 min, one directory per attempt:
# (1) polluted control: prior N=2 work, then measure - expect the +12
# ms class (the internal validity check; if it does NOT reproduce the
# pollution, the run is void and it is said so);
# (2) free and reload: after the prior work, delete the model
# instance, then load ONE fresh instance (never two resident) and
# measure;
# (3) free, reload, and a pool release: same as (2) plus an explicit
# allocator pool release before the measure - the named call in the
# log: mx.clear_cache() (the allocator's cached-buffer release - the
# pool release); if the wheel exposes no release call, the arm is
# dropped and it is said in one line rather than improvising a second
# workaround (the wheel exposes mx.clear_cache(), stated in the log).
# THE PRE-REGISTERED READ (the asymmetry is the point): (2) clean ->
# the carried state is INSTANCE-OWNED (a fix path exists: reset or
# recreate the instance's state); (2) polluted but (3) clean -> the
# ALLOCATOR POOL retains it (fix path: release/reuse policy); (2) AND
# (3) polluted -> it is below both, in the DEVICE/BACKEND LAYER, and
# that is the honest answer - the hunt then goes to the per-op timing
# (the P5c split), not to another instance trick. No fourth arm, and
# no machine framing in the root-cause line. The prior work (the
# full(2) on the original instance A) is shared between arms (2) and
# (3) - the state under test is the process-wide residue of A's
# full(2); if arm (2) is clean and arm (3) is polluted, that is a
# protocol artifact (the pool release should only clean, not
# pollute), stated. NO NEW PROBES: the per-measure memory triple
# (mx.get_active_memory / get_peak_memory / get_cache_memory) + the
# [gemm-decide] count per measure (the P3J-MEASURE-START/END markers,
# the post-run count between the markers) are enough; the wheel's
# atexit dumps are the counters, the P1B bank's dump the baseline
# (the dequant cache is ON: the working-set class is retained, as
# always). ONE OUTPUT DIRECTORY PER ATTEMPT (the clobber finding:
# /tmp/p3j_a1, /tmp/p3j_a2, ...; the FRESH/ATTEMPT guard). DRY=1
# prints the resolved command lines + the digests (the C15
# pre-flight, side-effect-free), no GPU. One run, phi4, ~2 min, the
# db23de31 build (the c2b venv), nohup so a dropped ssh cannot stall
# it.
set -u
VENV=${VENV-$HOME/.venvs/mlx-rocm-c2b/bin/python}
SCRIPT=${SCRIPT-$HOME/mlx-rocm/harness/p3j_singleinstance.py}
ATTEMPT=${ATTEMPT-1}
OUT=${OUT-/tmp/p3j_a$ATTEMPT}
[ -n "$VENV" ] || { echo "P3J-ABORT VENV empty"; exit 1; }
[ -n "$SCRIPT" ] || { echo "P3J-ABORT SCRIPT empty"; exit 1; }
[ -n "$OUT" ] || { echo "P3J-ABORT OUT empty"; exit 1; }
if [ -d "$OUT" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "P3J-ABORT OUT exists (the clobber guard: one output dir per attempt - set FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
cd "$HOME/mlx-rocm"
# the wheel + libmlx digest from ONE place (the venv path - no `import
# mlx` from the CWD: the repo mlx/ namespace dir shadows the venv
# package, the P3c-r1 provenance hole)
VENVDIR=$(dirname "$(dirname "$VENV")")
LIB="$VENVDIR/lib/python3.14/site-packages/mlx/lib/libmlx.so"
if [ "${DRY:-0}" = "1" ]; then
    echo "P3J-DRY venv=$VENV"
    echo "P3J-DRY script=$SCRIPT"
    echo "P3J-DRY out=$OUT (attempt $ATTEMPT)"
    echo "P3J-DRY script_md5=$(md5sum "$SCRIPT" | cut -d" " -f1)"
    "$VENV" -c "import importlib.metadata as m; print('P3J-DRY wheel', m.version('mlx'))"
    md5sum "$LIB" | awk '{print "P3J-DRY libmlx_md5", $1}'
    echo "P3J-DRY resolved: P3J_OUT=$OUT $VENV $SCRIPT > $OUT/p3j.out 2>&1"
    exit 0
fi
mkdir -p "$OUT"
echo "P3J-START $(date -u +%H:%M:%S) script_md5=$(md5sum "$SCRIPT" | cut -d" " -f1) attempt=$ATTEMPT"
"$VENV" -c "import importlib.metadata as m; print('P3J-BASEWHEEL', m.version('mlx'))"
md5sum "$LIB" | awk '{print "P3J-LIBMD5", $1}'
P3J_OUT="$OUT" "$VENV" "$SCRIPT" > "$OUT/p3j.out" 2>&1
echo "P3J-RC rc=$?"
# the audit's free addition: the [gemm-decide] line count per measure
# (between the P3J-MEASURE-START/END markers in the log)
"$VENV" - "$OUT" <<'PYEOF'
import json, os, re, sys
out = sys.argv[1]
log = open(os.path.join(out, "p3j.out")).read().splitlines()
counts = {}
cur = None
for ln in log:
    m = re.match(r"P3J-MEASURE-START (\S+) N=(\d+) i=(\d+)", ln)
    if m:
        cur = (m.group(1), int(m.group(2)), int(m.group(3)))
        counts[cur] = 0
        continue
    if ln.startswith("P3J-MEASURE-END"):
        cur = None
        continue
    if cur and "[gemm-decide]" in ln:
        counts[cur] += 1
arm_files = {"polluted": "polluted_N2", "freereload": "freereload_N2", "freereloadrelease": "freereloadrelease_N2"}
for (arm, n, i), c in sorted(counts.items(), key=lambda kv: (kv[0][2], kv[0][0])):
    fname = arm_files.get(arm, arm)
    path = os.path.join(out, "%s.json" % fname)
    if os.path.exists(path):
        rec = json.load(open(path))
        rec.setdefault("gemm_decide_counts", {})[str(i)] = c
        json.dump(rec, open(path, "w"), indent=1)
    print("P3J-GEMLINE %s N=%d i=%d gemm_decide=%d" % (arm, n, i, c), flush=True)
with open(os.path.join(out, "p3j_gemdecide_counts.txt"), "w") as f:
    for (arm, n, i), c in sorted(counts.items(), key=lambda kv: (kv[0][2], kv[0][0])):
        f.write("%s N=%d i=%d gemm_decide=%d\n" % (arm, n, i, c))
PYEOF
grep -E "P3J-ARM |P3J-RC|P3J-POOL-RELEASE" "$OUT/p3j.out" | head -10
echo "P3J-DONE $(date -u +%H:%M:%S)"
