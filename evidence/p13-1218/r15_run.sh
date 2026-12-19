#!/bin/bash
# ROUND 15 (the cloudy 01:12Z ruling, item 4): the drain question at the
# PREFILL shape, 3 arms, one per process, ~1 min of card, no build:
# - Arm A = the projection at the PREFILL shape (all 978 positions, its
#   own device-wide completion sync).
# - Arm B = the projection at the LAST-POSITION shape (1 row - the
#   decode shape, the t4110 arm-A class).
# - Arm C = the no-op floor.
# READS (pre-registered, printed before the run): A ~90 ms and B ~4 ms
# -> the excess is the full-position projection, the fix is a work
# reduction (compute the logits the generation actually needs), and the
# phi4 prefill wall lands ~122 ms, past the 80 milestone on that face;
# A ~= B -> it is not a positions problem and the table-staging class
# carries the target. NO third interpretation. Bank all three arm logs
# with a manifest either way. NO SPEED SENTENCE (the standing instrument
# rule). The battery runs under the gpu.lock.1 hold (one GPU job at a
# time, the lane rule); 3 arms, sequential, one process each.
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p132b}
OUT=${OUT-$BASE/r15a$ATTEMPT}
PY=${PY-$HOME/.venvs/mlx-rocm-p13/bin/python}
TOOL=${TOOL-$HOME/llama.cpp/evidence/p13-1218/r15_probe.py}
MODEL=models/Phi-4-mini-instruct-q8full
PROMPT=$HOME/mlx-rocm/harness/battery/identity_prompt.txt
if [ "${DRY:-0}" = "1" ]; then
    echo "R15-DRY py=$PY tool=$TOOL out=$OUT (attempt $ATTEMPT)"
    md5sum "$TOOL" 2>/dev/null | awk '{print "R15-DRY tool_md5", $1}'
    md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" 2>/dev/null | awk '{print "R15-DRY wheel_so_md5", $1}'
    echo "R15-DRY arms (3, sequential, one process each): A (the projection at the prefill shape, all 978 positions) B (the projection at the last-position shape, 1 row) C (the no-op floor)"
    echo "R15-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "R15-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT"
echo "R15-START $(date -u +%H:%M:%S) attempt=$ATTEMPT" > "$OUT/session.log"
md5sum "$TOOL" | awk '{print "R15-TOOL-MD5 " $1}' >> "$OUT/session.log"
md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" | awk '{print "R15-WHEEL-SO-MD5 " $1}' >> "$OUT/session.log"
cd "$HOME"
exec 9>/home/andryo/gpu.lock.1
if ! flock -n 9; then
    echo "R15-ABORT gpu.lock.1 held by another job" >> "$OUT/session.log"
    exit 1
fi
for ARM in A B C; do
    LOG="$OUT/phi4_r15_${ARM}.log"
    timeout 300 "$PY" "$TOOL" "$MODEL" "$PROMPT" "$ARM" > "$LOG" 2>&1
    rc=$?
    echo "R15-ARM $ARM rc=$rc" >> "$OUT/session.log"
    grep -a "^B-R15" "$LOG" >> "$OUT/session.log"
done
echo "R15-DONE $(date -u +%H:%M:%S)" >> "$OUT/session.log"
