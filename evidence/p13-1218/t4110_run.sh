#!/bin/bash
# t4110 DECISIVE TEST (the cloudy 22:5xZ ruling, item 4 - run FIRST, before
# ROUND 14): the LMHEAD_M projection (the f32 logits matmul, the 3.8836 ms
# row) - real work or absorbed backlog (the queue drain)? 3 arms, one per
# process, ~20 s of card, no build:
# - Arm A = the projection call only, timed with its OWN device-wide
#   completion sync, 30 steps at the decode shape (the kv 978 context).
# - Arm B = the DUMMY/no-op floor arm (the pure floor: the Python + the
#   empty completion latency).
# - Arm C = the same A arm repeated (the scatter control).
# PRE-REGISTERED READS (printed before the run): A - B in 3.5-4.2 ms/step
# -> the row is real work, the decode partition stands as shape-plus;
# A - B <= 0.6 ms -> the 3.88 ms is absorbed backlog, the "biggest item
# measured" is VOID, rounds 11-13 collapse to shape only. Bank all three
# arm logs with a manifest either way. NO SPEED SENTENCE (the standing
# instrument rule). The battery runs under the gpu.lock.1 hold (one GPU
# job at a time, the lane rule); 3 arms, sequential, one process each.
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p132b}
OUT=${OUT-$BASE/t4110a$ATTEMPT}
PY=${PY-$HOME/.venvs/mlx-rocm-p13/bin/python}
TOOL=${TOOL-$HOME/llama.cpp/evidence/p13-1218/t4110_probe.py}
MODEL=models/Phi-4-mini-instruct-q8full
PROMPT=$HOME/mlx-rocm/harness/battery/identity_prompt.txt
if [ "${DRY:-0}" = "1" ]; then
    echo "T4110-DRY py=$PY tool=$TOOL out=$OUT (attempt $ATTEMPT)"
    md5sum "$TOOL" 2>/dev/null | awk '{print "T4110-DRY tool_md5", $1}'
    md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" 2>/dev/null | awk '{print "T4110-DRY wheel_so_md5", $1}'
    echo "T4110-DRY arms (3, sequential, one process each): A (the projection) B (the dummy floor) C (the A repeat, the scatter control)"
    echo "T4110-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "T4110-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT"
echo "T4110-START $(date -u +%H:%M:%S) attempt=$ATTEMPT" > "$OUT/session.log"
md5sum "$TOOL" | awk '{print "T4110-TOOL-MD5 " $1}' >> "$OUT/session.log"
md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" | awk '{print "T4110-WHEEL-SO-MD5 " $1}' >> "$OUT/session.log"
cd "$HOME"
exec 9>/home/andryo/gpu.lock.1
if ! flock -n 9; then
    echo "T4110-ABORT gpu.lock.1 held by another job" >> "$OUT/session.log"
    exit 1
fi
for ARM in A B C; do
    LOG="$OUT/t4110_${ARM}.log"
    timeout 300 "$PY" "$TOOL" "$MODEL" "$PROMPT" "$ARM" > "$LOG" 2>&1
    rc=$?
    echo "T4110-ARM $ARM rc=$rc" >> "$OUT/session.log"
    grep -a "^B-T4110" "$LOG" >> "$OUT/session.log"
done
echo "T4110-DONE $(date -u +%H:%M:%S)" >> "$OUT/session.log"
