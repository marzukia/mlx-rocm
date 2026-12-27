#!/bin/bash
# P3k (cloudy 12-18, the carrier identification, 1 run, ~1-2 min,
# the graded regime, the dequant cache ON as always): P3j fired
# branch (a) - the carried state is INSTANCE-OWNED (the free+reload
# cleared the +12 ms penalty; the scope: the reload changed several
# things at once - new weight tensors, new per-tensor cache entries -
# so we know WHERE (the instance) and not WHAT). P3k separates the
# components of the reload WITHOUT a reload:
# (1) pollution (the N=2 prior work) -> measure: the internal
# validity check - if it does NOT reproduce the ~+12 ms class (the
# P3j polluted_N2 160.39 class), the run is VOID and it is reported
# as void;
# (2) pollution -> the compiled-kernel / graph-cache reset
# (mx.clear_cache(), the call named in the log) WITHOUT any reload ->
# measure: the highest-value arm of the night - if it clears, the
# carrier is the compiled-kernel/graph cache and the fix is one call
# in our own path, worth 23.8-24.8 ms = 13.8-14.3% of that face's
# wall and 52-54% of the 45.88 ms the 80% wall needs;
# (3) pollution -> the stream reset (drop and recreate the generation
# stream the instance uses, WITHOUT a reload: the old stream object
# is dropped (the refcount release), a new thread-local stream is
# created (mx.new_thread_local_stream(mx.default_device()) - verified
# non-idempotent: each call is a new object), and the region runs on
# the new stream via the explicit-stream form of the battery's exact
# timed region (the identity_run body with the stream argument made
# explicit - the same work, the same generate_step call, the new
# stream object, stated)) -> measure.
# EVIDENCE RULE (per reset arm, printed in that arm's own log lines):
# the memory triple (mx.get_active_memory / get_peak_memory /
# get_cache_memory) immediately BEFORE and AFTER the reset call, so a
# call that changes nothing is recorded as VACUOUS (an arm whose
# action is not evidenced in the log is VACUOUS, not negative - the
# P3j arm-3 lesson, on the record). THE EFFECT IS STATED AS THE
# REGION WALL vs THE POLLUTED CONTROL, AND THE DELTA AGAINST THE
# BASELINE CLASS - BOTH NUMBERS, NEVER ONE. NO NEW PROBES beyond the
# evidence rule (the per-measure memory triple + the [gemm-decide]
# count per measure via the markers are enough; the wheel's atexit
# dumps are the counters, the P1B bank's dump the baseline - the
# dequant cache is ON: the working-set class is retained, as always).
# THE PRE-REGISTERED READ (the asymmetry is the point): (a) arm (2)
# returns the region to the baseline class (the ~148-152 class) ->
# the carrier is the compiled-kernel/graph cache (the fix: one call
# in our own path); (b) arm (2) does NOT clear (the region stays the
# +12 ms class) -> the carrier is not in what mx.clear_cache()
# releases (the call is VACUOUS if the memory triple is unchanged,
# stated); (c) arm (3) returns the region to the baseline class ->
# the stream is the carrier (the fix: the stream reset in our own
# path); (d) arm (3) does NOT clear -> the stream is not the
# carrier; (e) BOTH (2) and (3) do not clear -> the carrier is
# neither the compiled-kernel/graph cache nor the stream: it travels
# with the instance's state (the P3j scope: the new weight tensors +
# the per-tensor cache entries) - the fix path remains the instance
# reset/reload, and the hunt goes to the per-op timing (the P5c
# split), not to another instance trick. No fourth arm, and no
# machine framing in the root-cause line. ONE OUTPUT DIRECTORY PER
# ATTEMPT (the clobber finding: /tmp/p3k_a1, /tmp/p3k_a2, ...; the
# FRESH/ATTEMPT guard). DRY=1 prints the resolved command lines + the
# digests (the C15 pre-flight, side-effect-free), no GPU. One run,
# phi4, ~1-2 min, the db23de31 build (the c2b venv), nohup so a
# dropped ssh cannot stall it.
set -u
VENV=${VENV-$HOME/.venvs/mlx-rocm-c2b/bin/python}
SCRIPT=${SCRIPT-$HOME/mlx-rocm/harness/p3k_carrier.py}
ATTEMPT=${ATTEMPT-1}
OUT=${OUT-/tmp/p3k_a$ATTEMPT}
[ -n "$VENV" ] || { echo "P3K-ABORT VENV empty"; exit 1; }
[ -n "$SCRIPT" ] || { echo "P3K-ABORT SCRIPT empty"; exit 1; }
[ -n "$OUT" ] || { echo "P3K-ABORT OUT empty"; exit 1; }
if [ -d "$OUT" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "P3K-ABORT OUT exists (the clobber guard: one output dir per attempt - set FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
cd "$HOME/mlx-rocm"
# the wheel + libmlx digest from ONE place (the venv path - no `import
# mlx` from the CWD: the repo mlx/ namespace dir shadows the venv
# package, the P3c-r1 provenance hole)
VENVDIR=$(dirname "$(dirname "$VENV")")
LIB="$VENVDIR/lib/python3.14/site-packages/mlx/lib/libmlx.so"
if [ "${DRY:-0}" = "1" ]; then
    echo "P3K-DRY venv=$VENV"
    echo "P3K-DRY script=$SCRIPT"
    echo "P3K-DRY out=$OUT (attempt $ATTEMPT)"
    echo "P3K-DRY script_md5=$(md5sum "$SCRIPT" | cut -d" " -f1)"
    "$VENV" -c "import importlib.metadata as m; print('P3K-DRY wheel', m.version('mlx'))"
    md5sum "$LIB" | awk '{print "P3K-DRY libmlx_md5", $1}'
    echo "P3K-DRY resolved: P3K_OUT=$OUT $VENV $SCRIPT > $OUT/p3k.out 2>&1"
    exit 0
fi
mkdir -p "$OUT"
echo "P3K-START $(date -u +%H:%M:%S) script_md5=$(md5sum "$SCRIPT" | cut -d" " -f1) attempt=$ATTEMPT"
"$VENV" -c "import importlib.metadata as m; print('P3K-BASEWHEEL', m.version('mlx'))"
md5sum "$LIB" | awk '{print "P3K-LIBMD5", $1}'
P3K_OUT="$OUT" "$VENV" "$SCRIPT" > "$OUT/p3k.out" 2>&1
echo "P3K-RC rc=$?"
# the audit's free addition: the [gemm-decide] line count per measure
# (between the P3K-MEASURE-START/END markers in the log)
"$VENV" - "$OUT" <<'PYEOF'
import json, os, re, sys
out = sys.argv[1]
log = open(os.path.join(out, "p3k.out")).read().splitlines()
counts = {}
cur = None
for ln in log:
    m = re.match(r"P3K-MEASURE-START (\S+) N=(\d+) i=(\d+)", ln)
    if m:
        cur = (m.group(1), int(m.group(2)), int(m.group(3)))
        counts[cur] = 0
        continue
    if ln.startswith("P3K-MEASURE-END"):
        cur = None
        continue
    if cur and "[gemm-decide]" in ln:
        counts[cur] += 1
arm_files = {"polluted": "polluted_N2", "clear": "clear_N2", "streamreset": "streamreset_N2"}
for (arm, n, i), c in sorted(counts.items(), key=lambda kv: (kv[0][2], kv[0][0])):
    fname = arm_files.get(arm, arm)
    path = os.path.join(out, "%s.json" % fname)
    if os.path.exists(path):
        rec = json.load(open(path))
        rec.setdefault("gemm_decide_counts", {})[str(i)] = c
        json.dump(rec, open(path, "w"), indent=1)
    print("P3K-GEMLINE %s N=%d i=%d gemm_decide=%d" % (arm, n, i, c), flush=True)
with open(os.path.join(out, "p3k_gemdecide_counts.txt"), "w") as f:
    for (arm, n, i), c in sorted(counts.items(), key=lambda kv: (kv[0][2], kv[0][0])):
        f.write("%s N=%d i=%d gemm_decide=%d\n" % (arm, n, i, c))
PYEOF
grep -E "P3K-ARM |P3K-RC" "$OUT/p3k.out" | head -8
echo "P3K-DONE $(date -u +%H:%M:%S)"
