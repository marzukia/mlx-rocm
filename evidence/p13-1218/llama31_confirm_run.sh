#!/bin/bash
# Cloudy 10:35Z: llama31-8b confirmation, 20 attempts, 120 s bound.
set -u
ATTEMPT=${ATTEMPT-1}
export ATTEMPT
BASE=${BASE-/home/andryo/tmp-r29}
OUT=${OUT-$BASE/llama31-a$ATTEMPT}
REPO=${REPO-$HOME/mlx-rocm}
PY=${PY-$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/bin/python}
TOOL=$REPO/evidence/p13-1218/reading_board.py
FINALIZE=$REPO/evidence/p13-1218/llama31_confirm_finalize.py
SO=$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx/lib/libmlx.so
PROMPT=$REPO/harness/battery/identity_prompt.txt
EXPECTED_SO=7f741814096164ab1883328c11882965
FACE=llama31-8b
SRC=mlx-community/Llama-3.1-8B-Instruct-4bit
PER_FACE_BOUND=120
SESSION_BOUND=120
DRY_BUDGET_BYTES=12000000000
TMPDIR=${R29_TMPDIR-$BASE/tmp}
export TMPDIR
if [ -z "${BOX_NAME:-}" ]; then echo "LLAMA31-ABORT BOX_NAME must come from the environment"; exit 1; fi
export BOX_NAME
if [ "${DRY:-0}" = "1" ]; then
    cache=$HOME/.cache/huggingface/hub/models--mlx-community--Llama-3.1-8B-Instruct-4bit
    dir=$(find "$cache/snapshots" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | head -1)
    bytes=$(find -L "$dir" -name '*.safetensors' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {print s+0}')
    echo "LLAMA31-DRY py=$PY tool=$TOOL finalize=$FINALIZE out=$OUT repo=$REPO tmpdir=$TMPDIR reps=20 continue_on_error=1 churn_state_label=1 per_face_bound=$PER_FACE_BOUND session_bound=$SESSION_BOUND"
    md5sum "$TOOL" 2>/dev/null | awk '{print "LLAMA31-DRY tool_md5", $1}'
    md5sum "$FINALIZE" 2>/dev/null | awk '{print "LLAMA31-DRY finalize_md5", $1}'
    md5sum "$SO" 2>/dev/null | awk '{print "LLAMA31-DRY wheel_so_md5", $1}'
    echo "LLAMA31-DRY command=\"RB_REPS=20 RB_CONTINUE_ON_ERROR=1 RB_CHURN_STATE_LABEL=1 $PY $TOOL $FACE $SRC $OUT/raw\" weight_file_bytes=$bytes budget_bytes=$DRY_BUDGET_BYTES"
    if [ "$bytes" -eq 0 ] || [ "$bytes" -gt "$DRY_BUDGET_BYTES" ]; then echo "LLAMA31-DRY-BUDGET rc=1"; exit 1; fi
    echo "LLAMA31-DRY-BUDGET rc=0"
    echo "LLAMA31-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then echo "LLAMA31-ABORT $OUT exists and is non-empty"; exit 1; fi
mkdir -p "$OUT/raw" "$TMPDIR"
SESSION_RAW=$OUT/raw/session.log
echo "LLAMA31-START $(date -u +%H:%M:%S) attempt=$ATTEMPT face=$FACE reps=20 per_face_bound=$PER_FACE_BOUND session_bound=$SESSION_BOUND" > "$SESSION_RAW"
{
    echo "LLAMA31-TOOL-MD5 $(md5sum "$TOOL" | awk '{print $1}')"
    echo "LLAMA31-FINALIZE-MD5 $(md5sum "$FINALIZE" | awk '{print $1}')"
    echo "LLAMA31-WHEEL-SO-MD5 $(md5sum "$SO" | awk '{print $1}')"
    echo "LLAMA31-PROMPT-MD5 $(md5sum "$PROMPT" | awk '{print $1}')"
    echo "LLAMA31-CONFIG overrides=none continue_on_error=1 churn_state_label=1 box_name_source=environment"
} >> "$SESSION_RAW"
if [ "$(md5sum "$SO" | awk '{print $1}')" != "$EXPECTED_SO" ]; then echo "LLAMA31-ABORT wheel md5 mismatch" >> "$SESSION_RAW"; exit 1; fi
cd "$REPO" || exit 1
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then echo "LLAMA31-ABORT gpu.lock.1 held by another job" >> "$SESSION_RAW"; exit 1; fi
LOCKED=1
cleanup() { if [ "${LOCKED:-0}" = "1" ]; then flock -u 9; LOCKED=0; fi; }
trap cleanup EXIT
echo "LLAMA31-FACE-START $(date -u +%H:%M:%S) face=$FACE" >> "$SESSION_RAW"
arm_start=$(date +%s)
RB_REPS=20 RB_CONTINUE_ON_ERROR=1 RB_CHURN_STATE_LABEL=1 timeout "$PER_FACE_BOUND" "$PY" "$TOOL" "$FACE" "$SRC" "$OUT/raw" > "$OUT/raw/$FACE.log" 2>&1
face_rc=$?
echo "LLAMA31-FACE-DONE $(date -u +%H:%M:%S) face=$FACE rc=$face_rc elapsed_s=$(( $(date +%s)-arm_start ))" >> "$SESSION_RAW"
grep -a '^B-RB' "$OUT/raw/$FACE.log" >> "$SESSION_RAW" || true
python3 "$FINALIZE" "$OUT" "$HOME" "$BOX_NAME" "$TOOL" "$SO" "$PROMPT" "$face_rc" > "$OUT/raw/finalize.log" 2>&1
finalize_rc=$?
echo "LLAMA31-FINALIZE rc=$finalize_rc" >> "$SESSION_RAW"
if [ "$finalize_rc" -ne 0 ]; then face_rc=1; fi
if [ ! -s "$OUT/terminal.md" ]; then printf '# LLAMA31 20-REP CONFIRMATION terminal\n\nRun failed rc=%d; see raw logs. No read published.\n' "$face_rc" > "$OUT/terminal.md"; fi
echo "LLAMA31-DONE $(date -u +%H:%M:%S) rc=$face_rc" >> "$SESSION_RAW"
cleanup
trap - EXIT
exit "$face_rc"
