#!/bin/bash
# P3d (cloudy C9 ruling, 12-18): ROLLBACK + MINIMAL REBUILD. The P1B
# instrument BY REPO PATH, unchanged, plus EXACTLY ONE interleaved full
# 512-token generation immediately before each region measure. NOTHING
# else added - no snapshot() calls, no ctypes offsets, no cache-state
# walks. The counters come from the wheel's OWN atexit dumps ([qmm-
# dcache-stats] + [rocm-alloc-stats], already printing in these logs);
# the comparison is against the same dumps in the committed P1B bank
# (reports/p1b-1218/p1b.out). The pre-registered read is UNCHANGED:
# (a) evictions > 0 OR inserts jump in the P3d dump against the P1B dump
# AND the chunk wall lands ~140-145 ms -> the prepared-weights churn is
# the NAMED mechanism (prize 21.95 ms of 173.1 = 12.7% of that face's
# wall; phi4 58.8% -> ~67.4% of the 9609.1 anchor, STILL A FAIL at 80%);
# (b) dumps equivalent AND the chunk still ~143 -> the cache is not it,
# the named candidate becomes allocator/free-list state, and the one
# discriminator after that is a run that allocates and frees the same
# volume WITHOUT decoding. No third branch. DRY=1 prints the resolved
# command lines + the digests it will stamp (the C15 pre-flight), no
# GPU. One run, phi4, ~1-2 min, the db23de31 build (the c2b venv),
# nohup so a dropped ssh cannot stall it.
set -u
VENV=${VENV-$HOME/.venvs/mlx-rocm-c2b/bin/python}
SCRIPT=${SCRIPT-$HOME/mlx-rocm/harness/p3d_interleave.py}
OUT=${OUT-/tmp/p3d}
[ -n "$VENV" ] || { echo "P3D-ABORT VENV empty"; exit 1; }
[ -n "$SCRIPT" ] || { echo "P3D-ABORT SCRIPT empty"; exit 1; }
[ -n "$OUT" ] || { echo "P3D-ABORT OUT empty"; exit 1; }
mkdir -p "$OUT"
cd "$HOME/mlx-rocm"
# the wheel + libmlx digest from ONE place (the venv path - no `import
# mlx` from the CWD: the repo mlx/ namespace dir shadows the venv
# package, the P3c-r1 provenance hole)
VENVDIR=$(dirname "$(dirname "$VENV")")
LIB="$VENVDIR/lib/python3.14/site-packages/mlx/lib/libmlx.so"
if [ "${DRY:-0}" = "1" ]; then
    echo "P3D-DRY venv=$VENV"
    echo "P3D-DRY script=$SCRIPT"
    echo "P3D-DRY out=$OUT"
    echo "P3D-DRY script_md5=$(md5sum "$SCRIPT" | cut -d" " -f1)"
    "$VENV" -c "import importlib.metadata as m; print('P3D-DRY wheel', m.version('mlx'))"
    md5sum "$LIB" | awk '{print "P3D-DRY libmlx_md5", $1}'
    echo "P3D-DRY resolved: $VENV $SCRIPT > $OUT/p3d.out 2>&1"
    exit 0
fi
echo "P3D-START $(date -u +%H:%M:%S) script_md5=$(md5sum "$SCRIPT" | cut -d" " -f1)"
"$VENV" -c "import importlib.metadata as m; print('P3D-BASEWHEEL', m.version('mlx'))"
md5sum "$LIB" | awk '{print "P3D-LIBMD5", $1}'
"$VENV" "$SCRIPT" > "$OUT/p3d.out" 2>&1
echo "P3D-RC rc=$?"
echo "P3D-DONE $(date -u +%H:%M:%S)"
