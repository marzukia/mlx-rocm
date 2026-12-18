#!/bin/bash
# P13.2b round 3 (cloudy ruling 17:09Z, the decisive run, ~45 s of card, ONE
# session): the C shape (both arms: the arena armed after the prefill + the
# capture) with MLX_PURE_DEBUG=1, phi4, 10 steps, then the A arm (the arena
# only) with the per-step arena high_water (the B-HW lines: the +6.35 ms/step
# source measurement - the GEMM-workspace-overflow story stays
# named-but-unproven until this lands). THE GATE (pre-registered, cannot be
# dodged): the C arm's log MUST contain [sync] lines; zero [sync] lines = the
# run does not count and no outcome may be reported from it. Same rebuilt
# wheel (95d4361d) for both arms, the so md5 in each session, the session
# START line inside, one dir per attempt (r3a1). The last [sync] before the
# spin names the site (S1 only = the first sync blocks; S1-S4 no S5 = f.wait;
# S1-S5 no S6 = the second sync - since S5 returned in the no-arena shape,
# the expected stop is S2 or S6: the syncs themselves, not the wait).
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p132b}
OUT=${OUT-$BASE/r3a$ATTEMPT}
PY=${PY-$HOME/.venvs/mlx-rocm-p13/bin/python}
TOOL=${TOOL-$HOME/llama.cpp/evidence/p13-1218/p132b_diag.py}
MODEL=models/Phi-4-mini-instruct-q8full
PROMPT=$HOME/mlx-rocm/harness/battery/identity_prompt.txt
if [ "${DRY:-0}" = "1" ]; then
    echo "P132B-R3-DRY py=$PY"
    echo "P132B-R3-DRY tool=$TOOL"
    echo "P132B-R3-DRY out=$OUT (attempt $ATTEMPT)"
    md5sum "$TOOL" 2>/dev/null | awk '{print "P132B-R3-DRY tool_md5", $1}'
    md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" 2>/dev/null | awk '{print "P132B-R3-DRY wheel_so_md5", $1}'
    echo "P132B-R3-DRY arms: both (C, the spin-site bisect) then arena (A, the per-step high_water) - MLX_PURE_DEBUG=1, phi4, 10 steps, timeout 150 each"
    echo "P132B-R3-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "P132B-R3-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT"
echo "P132B-R3-START $(date -u +%H:%M:%S) attempt=$ATTEMPT" > "$OUT/session.log"
md5sum "$TOOL" | awk '{print "P132B-R3-TOOL-MD5 " $1}' >> "$OUT/session.log"
md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" | awk '{print "P132B-R3-WHEEL-SO-MD5 " $1}' >> "$OUT/session.log"
# arm 1: the C shape (both) - the spin-site bisect
MLX_PURE_DEBUG=1 timeout 150 "$PY" "$TOOL" "$MODEL" "$PROMPT" "both" 10 > "$OUT/both_result.log" 2>&1
rc=$?
echo "P132B-R3-ARM both rc=$rc (124 = the timeout = the spin; the last [sync] line before the spin = the site)" >> "$OUT/session.log"
syncs=$(grep -ac "^\[sync\]" "$OUT/both_result.log")
echo "P132B-R3-GATE both sync_lines=$syncs (ZERO = the run does not count, no outcome reported)" >> "$OUT/session.log"
grep -a "^B-\|^\[sync\]" "$OUT/both_result.log" >> "$OUT/session.log"
# arm 2: the A arm (the arena only) - the per-step high_water
MLX_PURE_DEBUG=1 timeout 150 "$PY" "$TOOL" "$MODEL" "$PROMPT" "arena" 10 > "$OUT/arena_result.log" 2>&1
rc=$?
echo "P132B-R3-ARM arena rc=$rc (the B-HW lines = the per-step working set above the floor 0)" >> "$OUT/session.log"
grep -a "^B-" "$OUT/arena_result.log" >> "$OUT/session.log"
echo "P132B-R3-DONE $(date -u +%H:%M:%S)" >> "$OUT/session.log"
