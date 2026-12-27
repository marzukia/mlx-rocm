#!/bin/bash
# P13.1 (cloudy P12 ruling, the per-op cost at the real shapes): 1 run,
# ~1 min of card. our own wheel (the installed battery wheel, the venv
# python): the per-token small-op classes on the model's dimensions
# (the config: hidden 3072, heads 24 / kv 8 / head_dim 128,
# intermediate 8192 - the stated deviation from the ruling's "2560"):
# the norm 1x3072, the rope q/k pairs, the residual adds 1x3072, the
# silu+mul at the intermediate width 1x8192, the transposes as they
# are actually called. The same protocol as the 4 KB arm (the
# dependency chain, med3, 3 point counts N = 50/200/800, the wall =
# the eval of the pre-built chain, the slope fit + the residuals
# printed). Deliverable: the per-class launch+execution cost, so the
# two halves of the rest bucket get measured rather than subtracted.
# GATES: the device-bound line, the probe md5 + the wheel core .so md5
# (the arm-own record per the standing fix), the resolved command line
# from the DRY, one directory per attempt, the session START/DONE
# stamps, no status lines while it runs.
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p13}
OUT=${OUT-$BASE/a$ATTEMPT}
PY=${PY-$HOME/.venvs/mlx-rocm/bin/python}
PROBE=${PROBE-$HOME/llama.cpp/evidence/p13-1218/p131_shapesprobe.py}

if [ "${DRY:-0}" = "1" ]; then
    SO=$(ls $HOME/.venvs/mlx-rocm/lib/python3.14/site-packages/mlx/lib/*.so 2>/dev/null | head -1)
    echo "P13-DRY py=$PY"
    echo "P13-DRY probe=$PROBE"
    echo "P13-DRY so=$SO"
    echo "P13-DRY out=$OUT (attempt $ATTEMPT)"
    md5sum "$PROBE" 2>/dev/null | awk '{print "P13-DRY probe_md5", $1}'
    md5sum "$SO" 2>/dev/null | awk '{print "P13-DRY so_md5", $1}'
    echo "P13-DRY run: $PY $PROBE (then the 6 per-class chains, N=50/200/800, med3 each, the slope fit + the residuals printed)"
    echo "P13-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi

[ -x "$PY" ] || { echo "P13-ABORT the venv python is missing"; exit 1; }
[ -f "$PROBE" ] || { echo "P13-ABORT the probe is missing"; exit 1; }
SO=$(ls $HOME/.venvs/mlx-rocm/lib/python3.14/site-packages/mlx/lib/*.so 2>/dev/null | head -1)
[ -n "$SO" ] || { echo "P13-ABORT the wheel core .so is missing"; exit 1; }
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "P13-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT"
LOG="$OUT/p131_run.log"
echo "P13-START $(date -u +%H:%M:%S) attempt=$ATTEMPT"
md5sum "$PROBE" | awk '{print "P13-PROBE-MD5", $1}'
md5sum "$SO" | awk '{print "P13-SO-MD5 (the arm-own record - no build for this arm, the installed wheel is the vehicle)", $1}'
echo "P13-RUN-CMD: $PY $PROBE (then the 6 per-class chains, N=50/200/800, med3 each, the slope fit + the residuals printed)"
"$PY" "$PROBE" > "$LOG" 2>&1
rc=$?
echo "P13-RUN-RC rc=$rc"
bound=$(grep -c "bound HIP device" "$LOG")
if [ "$bound" -ge 1 ]; then
    echo "P13-GATE1: the device-bound line present ($bound)"
else
    echo "P13-GATE1-FAIL: the device-bound line is MISSING - the run does not count (the CPU-run lesson)"
fi
grep -E "P131-|P131-DONE" "$LOG"
echo "P13-DONE $(date -u +%H:%M:%S) rc=$rc"
echo "P13-RESULT-FILES $(find "$OUT" -type f | wc -l)"
