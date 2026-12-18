#!/bin/bash
# P13.2b round 10 (the coverage audit, the cloudy ROUND 9 ruling item 4,
# cheap and decisive, one session, ~2 min, no build): enumerate what the
# instrument did not wrap (the ops in the 583 measured launches vs the
# 387 it saw, by class, from the same run's export_to_dot + the [cap]
# counter). One dir per attempt (r10a<attempt>); the per-run result file
# is named by the run it belongs to (phi4_r10a<attempt>.log - the C15
# class, the per-run naming).
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p132b}
OUT=${OUT-$BASE/r10a$ATTEMPT}
PY=${PY-$HOME/.venvs/mlx-rocm-p13/bin/python}
TOOL=${TOOL-$HOME/llama.cpp/evidence/p13-1218/r10_probe.py}
MODEL=models/Phi-4-mini-instruct-q8full
PROMPT=$HOME/mlx-rocm/harness/battery/identity_prompt.txt
if [ "${DRY:-0}" = "1" ]; then
    echo "R10-DRY py=$PY tool=$TOOL out=$OUT (attempt $ATTEMPT)"
    md5sum "$TOOL" 2>/dev/null | awk '{print "R10-DRY tool_md5", $1}'
    md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" 2>/dev/null | awk '{print "R10-DRY wheel_so_md5", $1}'
    echo "R10-DRY arms: the dot histogram (the measured primitive-op class, 5 steps) + the [cap] measured launch counter (the same wheel/session)"
    echo "R10-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "R10-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT"
echo "R10-START $(date -u +%H:%M:%S) attempt=$ATTEMPT" > "$OUT/session.log"
md5sum "$TOOL" | awk '{print "R10-TOOL-MD5 " $1}' >> "$OUT/session.log"
md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" | awk '{print "R10-WHEEL-SO-MD5 " $1}' >> "$OUT/session.log"
cd "$HOME"
MLX_PURE_DEBUG=1 timeout 300 "$PY" "$TOOL" "$MODEL" "$PROMPT" > "$OUT/phi4_r10a$ATTEMPT.log" 2>&1
rc=$?
echo "R10-ARM phi4_r10a$ATTEMPT rc=$rc" >> "$OUT/session.log"
grep -a "^B-" "$OUT/phi4_r10a$ATTEMPT.log" >> "$OUT/session.log"
echo "R10-DONE $(date -u +%H:%M:%S)" >> "$OUT/session.log"
