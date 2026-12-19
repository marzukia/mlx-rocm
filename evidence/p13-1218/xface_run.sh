#!/bin/bash
# CROSS-FACE projection reality test (cloudy 01:00Z order, item 2): the
# same A/B/C projection test as the t4110 decisive test on gemma-4-e4b +
# nemotron-e4b (the two worst writers, the 671M-param tables) with
# mistral-7b as the control. 3 faces x 3 arms = 9 processes, one arm per
# process, sequential, ~3 min of card, no build. The in-session floor
# (arm B per face) is the per-process control (the standing instrument
# rule). PRE-REGISTERED READS (printed before each arm): A - B >= 0.6
# ms/step -> real work on that face; <= 0.6 -> absorbed backlog (the row
# is VOID on that face); the A vs C sha match + the scatter < 5% is the
# gate. The byte floor (the table GB at ~1.79 TB/s) is printed per face;
# the excess = A - B - the floor. The cast row stays UNPRICED (the table
# is already f32 in arm A). Bank all arm logs with a manifest either
# way. NO SPEED SENTENCE (the standing instrument rule). The battery
# runs under the gpu.lock.1 hold (one GPU job at a time, the lane rule).
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p132b}
OUT=${OUT-$BASE/xfacea$ATTEMPT}
PY=${PY-$HOME/.venvs/mlx-rocm-p13/bin/python}
TOOL=${TOOL-$HOME/llama.cpp/evidence/p13-1218/xface_probe.py}
FACES="gemma-4-e4b:models/gemma-4-e4b-it-4bit
nemotron-e4b:models/Nemotron-3.5-Bolt-E4B-4bit
mistral-7b:mlx-community/Mistral-7B-Instruct-v0.3-4bit"
if [ "${DRY:-0}" = "1" ]; then
    echo "XFACE-DRY py=$PY tool=$TOOL out=$OUT (attempt $ATTEMPT)"
    md5sum "$TOOL" 2>/dev/null | awk '{print "XFACE-DRY tool_md5", $1}'
    md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" 2>/dev/null | awk '{print "XFACE-DRY wheel_so_md5", $1}'
    echo "XFACE-DRY arms (9, sequential, one process each): gemma-4-e4b / nemotron-e4b / mistral-7b (the control), each x A (the projection) B (the dummy floor) C (the A repeat, the scatter control)"
    echo "XFACE-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "XFACE-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT"
echo "XFACE-START $(date -u +%H:%M:%S) attempt=$ATTEMPT" > "$OUT/session.log"
md5sum "$TOOL" | awk '{print "XFACE-TOOL-MD5 " $1}' >> "$OUT/session.log"
md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" | awk '{print "XFACE-WHEEL-SO-MD5 " $1}' >> "$OUT/session.log"
cd "$HOME"
exec 9>/home/andryo/gpu.lock.1
if ! flock -n 9; then
    echo "XFACE-ABORT gpu.lock.1 held by another job" >> "$OUT/session.log"
    exit 1
fi
while IFS=: read -r face src; do
    for ARM in A B C; do
        LOG="$OUT/xface_${face}_${ARM}.log"
        timeout 600 "$PY" "$TOOL" "$face" "$src" "$ARM" > "$LOG" 2>&1
        rc=$?
        echo "XFACE-ARM $face $ARM rc=$rc" >> "$OUT/session.log"
        grep -a "^B-XFACE" "$LOG" >> "$OUT/session.log"
    done
done <<'FACES_EOF'
gemma-4-e4b:models/gemma-4-e4b-it-4bit
nemotron-e4b:models/Nemotron-3.5-Bolt-E4B-4bit
mistral-7b:mlx-community/Mistral-7B-Instruct-v0.3-4bit
FACES_EOF
echo "XFACE-DONE $(date -u +%H:%M:%S)" >> "$OUT/session.log"
