#!/bin/bash
# P3c (cloudy t4105 ordered experiment, 12-18): the reconstruction that
# lands ~150 ms (the P1B instrument, by repo path - not a /tmp copy) +
# EXACTLY ONE interleaved full 512-token generation immediately before
# each region measure, everything else byte-identical to P1B so the two
# are comparable. Prints before and after EVERY region measure: the
# dequant-cache counters (inserts / evictions / retained / hits) and the
# KV-cache + allocator state, plus the chunk wall per measure. One
# result file per measure (C15), the wheel + libmlx digest stamped in
# the log, nohup so a dropped ssh cannot stall it.
# THE PRE-REGISTERED READ (cloudy, no third branch): (a) evictions > 0
# OR inserts jump after the interleaved generation AND the chunk wall
# lands ~140-145 ms -> the mechanism is NAMED (the full generation
# churns the prepared-weights state, so the next prompt re-prepares
# inside the timed region); the prize is 21.95 ms of 173.1 = 12.7% of
# that face's wall, phi4 58.8% -> ~67.4% of the anchor (978 / 0.1511 =
# 6472 tok/s), which is STILL A FAIL at the 80% floor. (b) counters
# FLAT and the chunk still lands ~143 -> the cache is not it; the
# named candidate becomes allocator/free-list state and the one
# discriminator is a run that allocates and frees the same volume
# WITHOUT decoding. State which branch fired, record the counters, and
# stop there.
set -u
VENV=${VENV-$HOME/.venvs/mlx-rocm-c2b/bin/python}
SCRIPT=${SCRIPT-$HOME/mlx-rocm/harness/p3c_interleave.py}
OUT=${OUT-/tmp/p3c}
[ -n "$VENV" ] || { echo "P3C-ABORT VENV empty"; exit 1; }
[ -n "$SCRIPT" ] || { echo "P3C-ABORT SCRIPT empty"; exit 1; }
[ -n "$OUT" ] || { echo "P3C-ABORT OUT empty"; exit 1; }
mkdir -p "$OUT"
cd "$HOME/mlx-rocm"
echo "P3C-START $(date -u +%H:%M:%S) script_md5=$(md5sum "$SCRIPT" | cut -d" " -f1)"
# the wheel + libmlx digest from ONE place (the venv path - no `import mlx`
# from the CWD: the repo mlx/ namespace dir shadows the venv package, the
# P3c-r1 provenance hole). The venv layout is fixed: <venv>/bin/python ->
# <venv>/lib/python3.14/site-packages/mlx/lib/libmlx.so.
VENVDIR=$(dirname "$(dirname "$VENV")")
LIB="$VENVDIR/lib/python3.14/site-packages/mlx/lib/libmlx.so"
"$VENV" -c "import importlib.metadata as m; print('P3C-BASEWHEEL', m.version('mlx'))"
md5sum "$LIB" | awk '{print "P3C-LIBMD5", $1}'
"$VENV" "$SCRIPT" > "$OUT/p3c.out" 2>&1
echo "P3C-RC rc=$?"
echo "P3C-DONE $(date -u +%H:%M:%S)"
