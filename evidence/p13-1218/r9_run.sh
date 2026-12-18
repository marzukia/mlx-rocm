#!/bin/bash
# P13.2b round 9 (the cloudy ROUND 8 ruling item 5, the ACK: the next and
# only ordered work): OUR per-class time budget for the decode step, the
# k=1 serialized instrument (the P10/P11 protocol) applied to us. One
# session, one face (phi4-mini), no fix work. The gates by name: the
# ops-seen vs ops-expected line, the two-sided coverage band (85-100%),
# BOTH columns (serialized + floor-corrected) with the assumption and the
# arithmetic printed, and the wall pair before any table. One dir per
# attempt (r9a<attempt>); the per-run result file is named by the run it
# belongs to (phi4_r9a<attempt>.log - the C15 class, the per-run naming).
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p132b}
OUT=${OUT-$BASE/r9a$ATTEMPT}
PY=${PY-$HOME/.venvs/mlx-rocm-p13/bin/python}
TOOL=${TOOL-$HOME/llama.cpp/evidence/p13-1218/r9_probe.py}
MODEL=models/Phi-4-mini-instruct-q8full
PROMPT=$HOME/mlx-rocm/harness/battery/identity_prompt.txt
if [ "${DRY:-0}" = "1" ]; then
    echo "R9-DRY py=$PY tool=$TOOL out=$OUT (attempt $ATTEMPT)"
    md5sum "$TOOL" 2>/dev/null | awk '{print "R9-DRY tool_md5", $1}'
    md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" 2>/dev/null | awk '{print "R9-DRY wheel_so_md5", $1}'
    echo "R9-DRY arms: the un-instrumented (the r8a1 class) + the instrumented (the serialized), the per-class table both columns, the 10% coverage band"
    echo "R9-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "R9-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT"
echo "R9-START $(date -u +%H:%M:%S) attempt=$ATTEMPT" > "$OUT/session.log"
md5sum "$TOOL" | awk '{print "R9-TOOL-MD5 " $1}' >> "$OUT/session.log"
md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" | awk '{print "R9-WHEEL-SO-MD5 " $1}' >> "$OUT/session.log"
cd "$HOME"
MLX_PURE_DEBUG=1 timeout 600 "$PY" "$TOOL" "$MODEL" "$PROMPT" 30 > "$OUT/phi4_r9a$ATTEMPT.log" 2>&1
rc=$?
echo "R9-ARM phi4_r9a$ATTEMPT rc=$rc" >> "$OUT/session.log"
grep -a "^B-" "$OUT/phi4_r9a$ATTEMPT.log" >> "$OUT/session.log"
echo "R9-DONE $(date -u +%H:%M:%S)" >> "$OUT/session.log"
