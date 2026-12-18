#!/bin/bash
# P3f (cloudy, 12-18): the volume-ladder discriminator - the P3d
# per-measure protocol with N variable (the real generation, not the
# alloc/free substitute), the ladder extended DOWN (N = 1, 8, 64, 256,
# 512 - cloudy's mandatory change 1: if the effect appears at N=1,
# "prior-work volume" is dead on the spot and the decode-shape-state
# class is the named mechanism) and run FORWARD AND REVERSE in the
# same process (cloudy's mandatory change 2: a trend that tracks
# position in the run is NOT a volume effect - a volume mechanism must
# survive the reversal). med3 per arm; the per-arm wall AND remainder
# reported for both passes. One result file per arm (/tmp/p3f/
# <pass>_N<n>.json). Everything else byte-identical to P3d/P3e (the
# P1B instrument by repo path, the P1B warmup, the wheel's atexit dumps
# as the counters, the P1B bank's dump the baseline). THE PRE-REGISTERED
# READ (cloudy, no third branch): (a) the remainder scales monotonically
# with N in BOTH passes -> the mechanism is prior-work volume (the
# generator queue/teardown grows with the work done), fix = drain/
# teardown outside the timed region; (b) the remainder jumps to the P3d
# level at N=1 and stays flat -> the mechanism is the decode-shaped
# GEMM/plan state, the next discriminator is a run that calls the decode
# GEMM directly without a generation. DRY=1 prints the resolved command
# lines + the digests it will stamp (the C15 pre-flight), no GPU. One
# run, phi4, ~2 min, the db23de31 build (the c2b venv), nohup so a
# dropped ssh cannot stall it.
set -u
VENV=${VENV-$HOME/.venvs/mlx-rocm-c2b/bin/python}
SCRIPT=${SCRIPT-$HOME/mlx-rocm/harness/p3f_ladder.py}
OUT=${OUT-/tmp/p3f}
[ -n "$VENV" ] || { echo "P3F-ABORT VENV empty"; exit 1; }
[ -n "$SCRIPT" ] || { echo "P3F-ABORT SCRIPT empty"; exit 1; }
[ -n "$OUT" ] || { echo "P3F-ABORT OUT empty"; exit 1; }
mkdir -p "$OUT"
cd "$HOME/mlx-rocm"
# the wheel + libmlx digest from ONE place (the venv path - no `import
# mlx` from the CWD: the repo mlx/ namespace dir shadows the venv
# package, the P3c-r1 provenance hole)
VENVDIR=$(dirname "$(dirname "$VENV")")
LIB="$VENVDIR/lib/python3.14/site-packages/mlx/lib/libmlx.so"
if [ "${DRY:-0}" = "1" ]; then
    echo "P3F-DRY venv=$VENV"
    echo "P3F-DRY script=$SCRIPT"
    echo "P3F-DRY out=$OUT"
    echo "P3F-DRY script_md5=$(md5sum "$SCRIPT" | cut -d" " -f1)"
    "$VENV" -c "import importlib.metadata as m; print('P3F-DRY wheel', m.version('mlx'))"
    md5sum "$LIB" | awk '{print "P3F-DRY libmlx_md5", $1}'
    echo "P3F-DRY resolved: $VENV $SCRIPT > $OUT/p3f.out 2>&1"
    exit 0
fi
echo "P3F-START $(date -u +%H:%M:%S) script_md5=$(md5sum "$SCRIPT" | cut -d" " -f1)"
"$VENV" -c "import importlib.metadata as m; print('P3F-BASEWHEEL', m.version('mlx'))"
md5sum "$LIB" | awk '{print "P3F-LIBMD5", $1}'
"$VENV" "$SCRIPT" > "$OUT/p3f.out" 2>&1
echo "P3F-RC rc=$?"
echo "P3F-DONE $(date -u +%H:%M:%S)"
