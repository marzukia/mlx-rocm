#!/bin/bash
# P3h (cloudy 12-18, the fresh-instance discriminator, 1 run,
# ~1-2 min): P3g fired branch (b) (the device-wide wait does not
# restore the baseline: the cost is state carried across calls,
# established by the presence of a decode step rather than by volume;
# the queued-work class is dead on a proper instrument; the
# [gemm-decide] count is constant 375 per measure - the library does
# not re-decide plans in the slow region). THIS RUN SEPARATES
# PER-INSTANCE FROM PROCESS-GLOBAL: three arms, med3 each, one
# directory per attempt, DRY first, and the device-wide wait variant
# KEPT as a control arm (it is now our cleanest null):
# (ii) cross pollution FIRST (A must not have run the prior work
# itself - its warmup ended on the prefill class, the burned-off
# state per the P3f N=1 clean class): the N=2 prior work on a
# throwaway instance, then the region on the ORIGINAL instance
# (region only, no instrument on A, stated);
# (i) fresh instance: the prior N=2 work on A, then a fresh model
# instance's region (one fresh load, the 3 measures share the fresh
# instance - the inter-measure state is the N=1 class, the clean
# class per P3f, stated);
# (i-wait) the device-wide wait control: the same with a
# mx.synchronize() before each region measure (the named call: the
# wheel's top-level device sync, in contrast to the P3b drain = the
# stream-scoped mx.eval() on the generation stream);
# (0) the P3g protocol control (the same-instance N=2, the +12 ms
# reference in this process);
# (iii) the in-run N=1 repeat at the END of the sequence (the drift
# bound: the 3.2 ms position signal rides on the record every time).
# NO NEW PROBES: the per-measure memory triple
# (mx.get_active_memory / get_peak_memory / get_cache_memory) + the
# [gemm-decide] count per measure (the P3H-MEASURE-START/END
# markers, the post-run count between the markers) are enough; the
# wheel's OWN atexit dumps ([qmm-dcache-stats] + [rocm-alloc-stats])
# are the counters, the P1B bank's dump the baseline. THE
# PRE-REGISTERED READ (no third branch): (a) the fresh instance's
# region is clean (~149 class) AND the cross arm is clean -> the
# carried state is PER-INSTANCE (arm (i) is the fix path: a fresh
# instance for the graded prefill, or the instance-level teardown);
# (b) the fresh instance's region is still +12 ms (the ~161 class)
# AND/OR the cross arm is polluted -> the state is PROCESS-GLOBAL
# (allocator pool / backend handles - the dequant cache is
# exonerated by the flat counters) - the next discriminator is the
# subsystem identification (the allocator vs the backend/hipblaslt
# handles), brought as a design before it runs. No "state" as an
# answer, no machine framing. ONE OUTPUT DIRECTORY PER ATTEMPT (the
# clobber finding: /tmp/p3h_a1, /tmp/p3h_a2, ...; the FRESH/ATTEMPT
# guard). DRY=1 prints the resolved command lines + the digests it
# will stamp (the C15 pre-flight, side-effect-free), no GPU. One
# run, phi4, ~1-2 min, the db23de31 build (the c2b venv), nohup so a
# dropped ssh cannot stall it.
set -u
VENV=${VENV-$HOME/.venvs/mlx-rocm-c2b/bin/python}
SCRIPT=${SCRIPT-$HOME/mlx-rocm/harness/p3h_freshinstance.py}
ATTEMPT=${ATTEMPT-1}
OUT=${OUT-/tmp/p3h_a$ATTEMPT}
DCACHE_ENV=${DCACHE_ENV-0}
[ -n "$VENV" ] || { echo "P3H-ABORT VENV empty"; exit 1; }
[ -n "$SCRIPT" ] || { echo "P3H-ABORT SCRIPT empty"; exit 1; }
[ -n "$OUT" ] || { echo "P3H-ABORT OUT empty"; exit 1; }
if [ -d "$OUT" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "P3H-ABORT OUT exists (the clobber guard: one output dir per attempt - set FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
cd "$HOME/mlx-rocm"
# the wheel + libmlx digest from ONE place (the venv path - no `import
# mlx` from the CWD: the repo mlx/ namespace dir shadows the venv
# package, the P3c-r1 provenance hole)
VENVDIR=$(dirname "$(dirname "$VENV")")
LIB="$VENVDIR/lib/python3.14/site-packages/mlx/lib/libmlx.so"
if [ "${DRY:-0}" = "1" ]; then
    echo "P3H-DRY venv=$VENV"
    echo "P3H-DRY script=$SCRIPT"
    echo "P3H-DRY out=$OUT (attempt $ATTEMPT)"
    echo "P3H-DRY script_md5=$(md5sum "$SCRIPT" | cut -d" " -f1)"
    "$VENV" -c "import importlib.metadata as m; print('P3H-DRY wheel', m.version('mlx'))"
    md5sum "$LIB" | awk '{print "P3H-DRY libmlx_md5", $1}'
    echo "P3H-DRY resolved: MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES=$DCACHE_ENV P3H_OUT=$OUT $VENV $SCRIPT > $OUT/p3h.out 2>&1"
    exit 0
fi
mkdir -p "$OUT"
echo "P3H-START $(date -u +%H:%M:%S) script_md5=$(md5sum "$SCRIPT" | cut -d" " -f1) attempt=$ATTEMPT"
echo "P3H-DCACHE-OFF (the dcache env override = 0: the two-instance protocol on the 16 GB card - the shared 6.27 GB dcache + 2x phi4 q8full instances do not fit (attempt 1 OOM: HBM full after cache reclaim, the 15.2 GB peak); the read applies as a within-run relative comparison (the clean class = the tailN1 arm, the +12 ms class = the control arm); the dcache is exonerated (flat across P3d/P3e/P3f/P3g: inserts 125=125, 0 evictions) - turning it off removes a confound rather than adding one, stated)"
"$VENV" -c "import importlib.metadata as m; print('P3H-BASEWHEEL', m.version('mlx'))"
md5sum "$LIB" | awk '{print "P3H-LIBMD5", $1}'
MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES="$DCACHE_ENV" P3H_OUT="$OUT" "$VENV" "$SCRIPT" > "$OUT/p3h.out" 2>&1
echo "P3H-RC rc=$?"
# the audit's free addition: the [gemm-decide] line count per measure
# (between the P3H-MEASURE-START/END markers in the log)
"$VENV" - "$OUT" <<'PYEOF'
import json, os, re, sys
out = sys.argv[1]
log = open(os.path.join(out, "p3h.out")).read().splitlines()
counts = {}
cur = None
for ln in log:
    m = re.match(r"P3H-MEASURE-START (\S+) N=(\d+) i=(\d+)", ln)
    if m:
        cur = (m.group(1), int(m.group(2)), int(m.group(3)))
        counts[cur] = 0
        continue
    if ln.startswith("P3H-MEASURE-END"):
        cur = None
        continue
    if cur and "[gemm-decide]" in ln:
        counts[cur] += 1
for (arm, n, i), c in sorted(counts.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1])):
    fname = arm + ("_N2" if arm in ("cross", "fresh", "freshwait", "control") else "")
    path = os.path.join(out, "%s.json" % fname)
    if os.path.exists(path):
        rec = json.load(open(path))
        rec.setdefault("gemm_decide_counts", {})[str(i)] = c
        json.dump(rec, open(path, "w"), indent=1)
    print("P3H-GEMLINE %s N=%d i=%d gemm_decide=%d" % (arm, n, i, c), flush=True)
with open(os.path.join(out, "p3h_gemdecide_counts.txt"), "w") as f:
    for (arm, n, i), c in sorted(counts.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1])):
        f.write("%s N=%d i=%d gemm_decide=%d\n" % (arm, n, i, c))
PYEOF
grep -E "P3H-ARM |P3H-RC" "$OUT/p3h.out" | head -12
echo "P3H-DONE $(date -u +%H:%M:%S)"
