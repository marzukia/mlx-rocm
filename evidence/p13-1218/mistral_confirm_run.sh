#!/bin/bash
# Cloudy 09:20Z: mistral-7b alone, 20 attempts, churn labelled, 120 s bound.
set -u
ATTEMPT=${ATTEMPT-1}
export ATTEMPT
BASE=${BASE-/tmp/p132b}
OUT=${OUT-$BASE/mistral-a$ATTEMPT}
REPO=${REPO-$HOME/mlx-rocm}
PY=${PY-$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/bin/python}
TOOL=$REPO/evidence/p13-1218/reading_board.py
FINALIZE=$REPO/evidence/p13-1218/mistral_confirm_finalize.py
SO=$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx/lib/libmlx.so
PROMPT=$REPO/harness/battery/identity_prompt.txt
EXPECTED_SO=7f741814096164ab1883328c11882965
FACE=mistral-7b
SRC=mlx-community/Mistral-7B-Instruct-v0.3-4bit
PER_FACE_BOUND=120
SESSION_BOUND=120
DRY_BUDGET_BYTES=12000000000
if [ -z "${BOX_NAME:-}" ]; then echo "MISTRAL-ABORT BOX_NAME must come from the environment"; exit 1; fi
export BOX_NAME
if [ "${DRY:-0}" = "1" ]; then
    cache=$HOME/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit
    dir=$(find "$cache/snapshots" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | head -1)
    bytes=$(find -L "$dir" -name '*.safetensors' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {print s+0}')
    echo "MISTRAL-DRY py=$PY tool=$TOOL finalize=$FINALIZE out=$OUT repo=$REPO reps=20 continue_on_error=1 churn_state_label=1 per_face_bound=$PER_FACE_BOUND session_bound=$SESSION_BOUND"
    md5sum "$TOOL" 2>/dev/null | awk '{print "MISTRAL-DRY tool_md5", $1}'
    md5sum "$FINALIZE" 2>/dev/null | awk '{print "MISTRAL-DRY finalize_md5", $1}'
    md5sum "$SO" 2>/dev/null | awk '{print "MISTRAL-DRY wheel_so_md5", $1}'
    echo "MISTRAL-DRY command=\"RB_REPS=20 RB_CONTINUE_ON_ERROR=1 RB_CHURN_STATE_LABEL=1 $PY $TOOL $FACE $SRC $OUT/raw\" weight_file_bytes=$bytes budget_bytes=$DRY_BUDGET_BYTES"
    if [ "$bytes" -eq 0 ] || [ "$bytes" -gt "$DRY_BUDGET_BYTES" ]; then echo "MISTRAL-DRY-BUDGET rc=1"; exit 1; fi
    echo "MISTRAL-DRY-BUDGET rc=0"
    echo "MISTRAL-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then echo "MISTRAL-ABORT $OUT exists and is non-empty"; exit 1; fi
mkdir -p "$OUT/raw"
SESSION_RAW=$OUT/raw/session.log
echo "MISTRAL-START $(date -u +%H:%M:%S) attempt=$ATTEMPT face=$FACE reps=20 per_face_bound=$PER_FACE_BOUND session_bound=$SESSION_BOUND" > "$SESSION_RAW"
{
    echo "MISTRAL-TOOL-MD5 $(md5sum "$TOOL" | awk '{print $1}')"
    echo "MISTRAL-FINALIZE-MD5 $(md5sum "$FINALIZE" | awk '{print $1}')"
    echo "MISTRAL-WHEEL-SO-MD5 $(md5sum "$SO" | awk '{print $1}')"
    echo "MISTRAL-PROMPT-MD5 $(md5sum "$PROMPT" | awk '{print $1}')"
    echo "MISTRAL-CONFIG overrides=none continue_on_error=1 churn_state_label=1 box_name_source=environment"
} >> "$SESSION_RAW"
if [ "$(md5sum "$SO" | awk '{print $1}')" != "$EXPECTED_SO" ]; then echo "MISTRAL-ABORT wheel md5 mismatch" >> "$SESSION_RAW"; exit 1; fi
cd "$REPO" || exit 1
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then echo "MISTRAL-ABORT gpu.lock.1 held by another job" >> "$SESSION_RAW"; exit 1; fi
LOCKED=1
cleanup() { if [ "${LOCKED:-0}" = "1" ]; then flock -u 9; LOCKED=0; fi; }
trap cleanup EXIT
echo "MISTRAL-FACE-START $(date -u +%H:%M:%S) face=$FACE" >> "$SESSION_RAW"
arm_start=$(date +%s)
RB_REPS=20 RB_CONTINUE_ON_ERROR=1 RB_CHURN_STATE_LABEL=1 timeout "$PER_FACE_BOUND" "$PY" "$TOOL" "$FACE" "$SRC" "$OUT/raw" > "$OUT/raw/$FACE.log" 2>&1
face_rc=$?
echo "MISTRAL-FACE-DONE $(date -u +%H:%M:%S) face=$FACE rc=$face_rc elapsed_s=$(( $(date +%s)-arm_start ))" >> "$SESSION_RAW"
grep -a '^B-RB' "$OUT/raw/$FACE.log" >> "$SESSION_RAW" || true
python3 "$FINALIZE" "$OUT" "$HOME" "$BOX_NAME" "$TOOL" "$SO" "$PROMPT" "$face_rc" > "$OUT/raw/finalize.log" 2>&1
finalize_rc=$?
echo "MISTRAL-FINALIZE rc=$finalize_rc" >> "$SESSION_RAW"
if [ "$finalize_rc" -ne 0 ]; then face_rc=1; fi
if [ ! -s "$OUT/terminal.md" ]; then printf '# MISTRAL 20-REP CONFIRMATION terminal\n\nRun failed rc=%d; see raw logs. No read published.\n' "$face_rc" > "$OUT/terminal.md"; fi
echo "MISTRAL-DONE $(date -u +%H:%M:%S) rc=$face_rc" >> "$SESSION_RAW"
cleanup
trap - EXIT
exit "$face_rc"
