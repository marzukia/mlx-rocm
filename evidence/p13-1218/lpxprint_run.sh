#!/bin/bash
# ROUND 16 SWITCH-PROOF PRINT (the cloudy 03:26Z GO ruling): the print that
# decides whether lpxa1's 3.3 ms is a win or a null. 4 arms, one process
# each, sequential: phi4-mini REF, phi4-mini FIX, llama31-8b REF,
# llama31-8b FIX. EVERY arm prints, in order: (1) the venv path; (2) the
# model-file path + md5 of the file the flag lives in + the site-packages
# check; (3) the grep count of the flag string; (4) the flag VALUE read at
# call time (the f32_logits debug print); (5) the logits SHAPE returned;
# (6) the prefill wall, 3 reps, median + the decode leg; (7) the
# export_to_dot histogram of the prefill forward; (8) the output stream
# sha per arm. PRE-REGISTERED READS (a)/(b)/(c) printed before each arm.
# GATES: same wheel and venv in both arms; the streams must match or it is
# a finding, not a result; NO speed sentence beyond the paired deltas; NO
# PR, NO battery, NO mistral re-run until the cloudy ruling on this print.
# One result file per run; rc printed per arm in the session log.
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p132b}
OUT=${OUT-$BASE/lpxprinta$ATTEMPT}
PY=${PY-$HOME/.venvs/mlx-rocm-p13/bin/python}
TOOL=${TOOL-$HOME/llama.cpp/evidence/p13-1218/lpxprint.py}
if [ "${DRY:-0}" = "1" ]; then
    echo "LPXPRINT-DRY py=$PY tool=$TOOL out=$OUT (attempt $ATTEMPT)"
    md5sum "$TOOL" 2>/dev/null | awk '{print "LPXPRINT-DRY tool_md5", $1}'
    md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" 2>/dev/null | awk '{print "LPXPRINT-DRY wheel_so_md5", $1}'
    md5sum "$HOME/mlx-rocm/harness/f32_logits.py" 2>/dev/null | awk '{print "LPXPRINT-DRY flagfile_md5", $1}'
    echo "LPXPRINT-DRY arms (4, sequential, one process each): phi4-mini REF, phi4-mini FIX, llama31-8b REF, llama31-8b FIX"
    echo "LPXPRINT-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "LPXPRINT-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT"
echo "LPXPRINT-START $(date -u +%H:%M:%S) attempt=$ATTEMPT" > "$OUT/session.log"
md5sum "$TOOL" | awk '{print "LPXPRINT-TOOL-MD5 " $1}' >> "$OUT/session.log"
md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" | awk '{print "LPXPRINT-WHEEL-SO-MD5 " $1}' >> "$OUT/session.log"
md5sum "$HOME/mlx-rocm/harness/f32_logits.py" | awk '{print "LPXPRINT-FLAGFILE-MD5 " $1}' >> "$OUT/session.log"
cd "$HOME"
exec 9>/home/andryo/gpu.lock.1
if ! flock -n 9; then
    echo "LPXPRINT-ABORT gpu.lock.1 held by another job" >> "$OUT/session.log"
    exit 1
fi
run_arm() {
    face=$1; src=$2; arm=$3
    LOG="$OUT/lpxprint_${face}_${arm}.log"
    timeout 600 "$PY" "$TOOL" "$face" "$src" "$arm" "$OUT/prefill_${face}_${arm}.dot" > "$LOG" 2>&1
    rc=$?
    echo "LPXPRINT-ARM $face $arm rc=$rc" >> "$OUT/session.log"
    grep -a "^B-LPXPRINT\|^B-LPXDBG" "$LOG" >> "$OUT/session.log"
}
run_arm phi4-mini models/Phi-4-mini-instruct-q8full REF
run_arm phi4-mini models/Phi-4-mini-instruct-q8full FIX
run_arm llama31-8b mlx-community/Llama-3.1-8B-Instruct-4bit REF
run_arm llama31-8b mlx-community/Llama-3.1-8B-Instruct-4bit FIX
echo "LPXPRINT-DONE $(date -u +%H:%M:%S)" >> "$OUT/session.log"
