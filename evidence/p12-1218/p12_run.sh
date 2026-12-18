#!/bin/bash
# P12.1 (cloudy P11+P11b ruling, the per-launch cost, measured directly):
# 1 run, ~30 s of card. our own wheel (the installed battery wheel,
# the W3 probe class, the venv python): a chain of N tiny elementwise
# ops (N = 100/400/1600, the same tensor, med3 each), wall time vs N;
# the slope = our microseconds-per-launch, measured rather than
# inferred (kills the "13 us each" arithmetic in favour of a
# measurement; the P12.3 design input).
# GATES (the standing set + the P11+P11b ruling's fix): the
# device-bound line (the offload equivalent for our wheel: "[mlx-rocm]
# bound HIP device"), the vehicle md5 per arm against THAT ARM'S OWN
# record (no build for this arm - the vehicle is the installed wheel;
# the arm's own run log stamps the wheel core .so md5 + the probe
# md5, never a previous arm's build), the resolved command line from
# the DRY, one directory per attempt, the session START/DONE stamps,
# no status lines while it runs.
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p12}
OUT=${OUT-$BASE/a$ATTEMPT}
PY=${PY-$HOME/.venvs/mlx-rocm/bin/python}
PROBE=${PROBE-$HOME/llama.cpp/evidence/p12-1218/p121_launchprobe.py}
SO=${SO-}

if [ "${DRY:-0}" = "1" ]; then
    # the vehicle .so (the wheel's core binary - the md5 target for
    # this arm's own record)
    SO=$(ls $HOME/.venvs/mlx-rocm/lib/python3.14/site-packages/mlx/lib/*.so 2>/dev/null | head -1)
    echo "P12-DRY py=$PY"
    echo "P12-DRY probe=$PROBE"
    echo "P12-DRY so=$SO"
    echo "P12-DRY out=$OUT (attempt $ATTEMPT)"
    md5sum "$PROBE" 2>/dev/null | awk '{print "P12-DRY probe_md5", $1}'
    md5sum "$SO" 2>/dev/null | awk '{print "P12-DRY so_md5", $1}'
    echo "P12-DRY run: $PY $PROBE (then the N=100/400/1600 chains, med3 each, the slope + the per-candidate projection)"
    echo "P12-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi

[ -x "$PY" ] || { echo "P12-ABORT the venv python is missing"; exit 1; }
[ -f "$PROBE" ] || { echo "P12-ABORT the probe is missing"; exit 1; }
SO=$(ls $HOME/.venvs/mlx-rocm/lib/python3.14/site-packages/mlx/lib/*.so 2>/dev/null | head -1)
[ -n "$SO" ] || { echo "P12-ABORT the wheel core .so is missing"; exit 1; }
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "P12-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT"
LOG="$OUT/p121_run.log"
echo "P12-START $(date -u +%H:%M:%S) attempt=$ATTEMPT"
md5sum "$PROBE" | awk '{print "P12-PROBE-MD5", $1}'
md5sum "$SO" | awk '{print "P12-SO-MD5 (the arm-own record - no build for this arm, the installed wheel is the vehicle)", $1}'
echo "P12-RUN-CMD: $PY $PROBE (then the N=100/400/1600 chains, med3 each, the slope + the per-candidate projection)"
"$PY" "$PROBE" > "$LOG" 2>&1
rc=$?
echo "P12-RUN-RC rc=$rc"
# the device-bound gate (the offload equivalent for our wheel)
bound=$(grep -c "bound HIP device" "$LOG")
if [ "$bound" -ge 1 ]; then
    echo "P12-GATE1: the device-bound line present ($bound)"
else
    echo "P12-GATE1-FAIL: the device-bound line is MISSING - the run does not count (the CPU-run lesson)"
fi
grep -E "P121-N=|P121-SLOPE|P121-CANDIDATE|P121-DONE" "$LOG"
echo "P12-DONE $(date -u +%H:%M:%S) rc=$rc"
echo "P12-RESULT-FILES $(find "$OUT" -type f | wc -l)"
