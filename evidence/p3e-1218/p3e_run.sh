#!/bin/bash
# P3e (cloudy C9 branch-(b) discriminator, 12-18): take P3d exactly as
# it is and REPLACE the interleaved 512-token generation with an
# allocation+free of the same volume and the same shape classes the
# generation touched (the KV + intermediate tensors, no model call, no
# decoding). Everything else byte-identical to P3d. The counters come
# from the wheel's OWN atexit dumps ([qmm-dcache-stats] + [rocm-
# alloc-stats]); the comparison is against the same dumps in the
# committed P1B bank (reports/p1b-1218/p1b.out) + the P3d run
# (reports/p3d-1218/p3d.out). THE PRE-REGISTERED READ (cloudy, no
# third branch): (a) the region lands ~173 -> the allocator
# reclaim/free-list path is the NAMED mechanism inside our timed
# region, the fix is structural (pre-size the pool / stop reclaim
# inside the timed region), prize 23.84 ms = 13.7% of that face's
# wall; (b) the region lands ~149-151 -> the allocator is not it
# either; then the remaining candidate is the generator/queue teardown
# and the discriminator is a volume ladder (interleave 64 / 256 / 512-
# token generations and report whether the remainder scales with prior
# volume) - bring that design before running it. DRY=1 prints the
# resolved command lines + the digests it will stamp (the C15
# pre-flight), no GPU. One run, phi4, ~1-2 min, the db23de31 build
# (the c2b venv), nohup so a dropped ssh cannot stall it.
set -u
VENV=${VENV-$HOME/.venvs/mlx-rocm-c2b/bin/python}
SCRIPT=${SCRIPT-$HOME/mlx-rocm/harness/p3e_allocfree.py}
OUT=${OUT-/tmp/p3e}
[ -n "$VENV" ] || { echo "P3E-ABORT VENV empty"; exit 1; }
[ -n "$SCRIPT" ] || { echo "P3E-ABORT SCRIPT empty"; exit 1; }
[ -n "$OUT" ] || { echo "P3E-ABORT OUT empty"; exit 1; }
mkdir -p "$OUT"
cd "$HOME/mlx-rocm"
# the wheel + libmlx digest from ONE place (the venv path - no `import
# mlx` from the CWD: the repo mlx/ namespace dir shadows the venv
# package, the P3c-r1 provenance hole)
VENVDIR=$(dirname "$(dirname "$VENV")")
LIB="$VENVDIR/lib/python3.14/site-packages/mlx/lib/libmlx.so"
if [ "${DRY:-0}" = "1" ]; then
    echo "P3E-DRY venv=$VENV"
    echo "P3E-DRY script=$SCRIPT"
    echo "P3E-DRY out=$OUT"
    echo "P3E-DRY script_md5=$(md5sum "$SCRIPT" | cut -d" " -f1)"
    "$VENV" -c "import importlib.metadata as m; print('P3E-DRY wheel', m.version('mlx'))"
    md5sum "$LIB" | awk '{print "P3E-DRY libmlx_md5", $1}'
    echo "P3E-DRY resolved: $VENV $SCRIPT > $OUT/p3e.out 2>&1"
    exit 0
fi
echo "P3E-START $(date -u +%H:%M:%S) script_md5=$(md5sum "$SCRIPT" | cut -d" " -f1)"
"$VENV" -c "import importlib.metadata as m; print('P3E-BASEWHEEL', m.version('mlx'))"
md5sum "$LIB" | awk '{print "P3E-LIBMD5", $1}'
"$VENV" "$SCRIPT" > "$OUT/p3e.out" 2>&1
echo "P3E-RC rc=$?"
echo "P3E-DONE $(date -u +%H:%M:%S)"
