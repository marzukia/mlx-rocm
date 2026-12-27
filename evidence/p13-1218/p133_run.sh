#!/bin/bash
# P13.3 (cloudy P13.2 status ruling, filling the GPU while the build
# loops): 1 run, ~1 min of card. The P13.1 shape-probe protocol at the
# PREFILL shapes (M=975 rows, the battery prompt class) for the
# small-op classes (the norms, rope, the adds, the gated multiply,
# the kv writes) - on the installed battery wheel (no wiring needed;
# the shape probe, not the capture arm).
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p133}
OUT=${OUT-$BASE/a$ATTEMPT}
PY=${PY-$HOME/.venvs/mlx-rocm/bin/python}
PROBE=${PROBE-$HOME/llama.cpp/evidence/p13-1218/p133_prefillprobe.py}
if [ "${DRY:-0}" = "1" ]; then
    echo "P133-DRY py=$PY"
    echo "P133-DRY probe=$PROBE"
    echo "P133-DRY out=$OUT (attempt $ATTEMPT)"
    md5sum "$PROBE" 2>/dev/null | awk '{print "P133-DRY probe_md5", $1}'
    echo "P133-DRY run: $PY $PROBE (then the 5 prefill-shape classes + the kv-write class, N=4/16/64, med3 each)"
    echo "P133-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
[ -x "$PY" ] || { echo "P133-ABORT the venv python is missing"; exit 1; }
[ -f "$PROBE" ] || { echo "P133-ABORT the probe is missing"; exit 1; }
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "P133-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT"
LOG="$OUT/p133_run.log"
echo "P133-START $(date -u +%H:%M:%S) attempt=$ATTEMPT"
md5sum "$PROBE" | awk '{print "P133-PROBE-MD5", $1}'
echo "P133-RUN-CMD: $PY $PROBE (then the 5 prefill-shape classes + the kv-write class, N=4/16/64, med3 each)"
"$PY" "$PROBE" > "$LOG" 2>&1
rc=$?
echo "P133-RUN-RC rc=$rc"
bound=$(grep -c "bound HIP device" "$LOG")
if [ "$bound" -ge 1 ]; then
    echo "P133-GATE1: the device-bound line present ($bound)"
else
    echo "P133-GATE1-FAIL: the device-bound line is MISSING - the run does not count (the CPU-run lesson)"
fi
grep -E "P133-|P133-DONE" "$LOG"
echo "P133-DONE $(date -u +%H:%M:%S) rc=$rc"
echo "P133-RESULT-FILES $(find "$OUT" -type f | wc -l)"
