#!/bin/bash
# ROUND 17B (the cloudy ROUND 16 ruling, ORDER ROUND 17): llama31-8b,
# DECODE ONLY, three arms to price the wrapper: A = unpatched (the
# git-history module), B = patched flag off, C = patched flag on. n=5 pure
# decode steps per arm (the w3decode class), ROTATED arm order across
# rounds (ABC/BCA/CAB) because the claim is under 2% and the decode floor
# is 0.4%. ONE result file per run; the stream sha per arm (all three must
# match); the venv + wheel md5 per arm. The debug print is OFF.
# PRE-REGISTERED READS: flag-on slower than BOTH other arms by more than
# that round's own spread = the flag branch itself is the cost (a code read
# at the wrapper first); flag-off differs from unpatched = the install
# carries a cost independent of the flag (the read moves to the patch
# site). NO speed sentence beyond the paired deltas; NO PR, NO battery,
# NO mistral re-run until the cloudy ruling.
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p132b}
OUT=${OUT-$BASE/lpx17b$ATTEMPT}
PY=${PY-$HOME/.venvs/mlx-rocm-p13/bin/python}
TOOL=${TOOL-$HOME/llama.cpp/evidence/p13-1218/lpx17b.py}
UNPATCHED=${UNPATCHED-$BASE/lpx17/f32_logits_unpatched.py}
if [ "${DRY:-0}" = "1" ]; then
    echo "L17B-DRY py=$PY tool=$TOOL out=$OUT unpatched=$UNPATCHED (attempt $ATTEMPT)"
    md5sum "$TOOL" 2>/dev/null | awk '{print "L17B-DRY tool_md5", $1}'
    md5sum "$UNPATCHED" 2>/dev/null | awk '{print "L17B-DRY unpatched_md5", $1}'
    md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" 2>/dev/null | awk '{print "L17B-DRY wheel_so_md5", $1}'
    echo "L17B-DRY arms (9, sequential, one process each, 3 rounds rotated ABC/BCA/CAB): llama31-8b decode only, n=5 med5 per arm"
    echo "L17B-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "L17B-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
[ -f "$UNPATCHED" ] || { echo "L17B-ABORT the unpatched module is missing: $UNPATCHED"; exit 1; }
mkdir -p "$OUT"
echo "L17B-START $(date -u +%H:%M:%S) attempt=$ATTEMPT" > "$OUT/session.log"
md5sum "$TOOL" | awk '{print "L17B-TOOL-MD5 " $1}' >> "$OUT/session.log"
md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" | awk '{print "L17B-WHEEL-SO-MD5 " $1}' >> "$OUT/session.log"
md5sum "$UNPATCHED" | awk '{print "L17B-UNPATCHED-MD5 " $1}' >> "$OUT/session.log"
md5sum "$HOME/mlx-rocm/harness/f32_logits.py" | awk '{print "L17B-FLAGFILE-MD5 " $1}' >> "$OUT/session.log"
cd "$HOME"
exec 9>/home/andryo/gpu.lock.1
if ! flock -n 9; then
    echo "L17B-ABORT gpu.lock.1 held by another job" >> "$OUT/session.log"
    exit 1
fi
run_arm() {
    variant=$1; rnd=$2
    LOG="$OUT/lpx17b_${variant}_r${rnd}.log"
    timeout 600 "$PY" "$TOOL" llama31-8b mlx-community/Llama-3.1-8B-Instruct-4bit "$variant" "$rnd" "$UNPATCHED" > "$LOG" 2>&1
    rc=$?
    echo "L17B-ARM $variant round=$rnd rc=$rc" >> "$OUT/session.log"
    grep -a "^B-L17B" "$LOG" >> "$OUT/session.log"
}
# round 1: ABC / round 2: BCA / round 3: CAB (the rotated order)
run_arm A 1; run_arm B 1; run_arm C 1
run_arm B 2; run_arm C 2; run_arm A 2
run_arm C 3; run_arm A 3; run_arm B 3
echo "L17B-DONE $(date -u +%H:%M:%S)" >> "$OUT/session.log"
