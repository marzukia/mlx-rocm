#!/bin/bash
# Seven-face decode battery: serial one-process-per-face, hard 720 s stop.
set -u
ATTEMPT=${ATTEMPT-1}
export ATTEMPT
BASE=${BASE-$HOME/tmp-r29}
OUT=${OUT-$BASE/decode-a$ATTEMPT}
REPO=${REPO-$HOME/mlx-rocm}
PY=${PY-$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/bin/python}
TOOL=$REPO/evidence/p13-1218/decode_battery.py
FINALIZE=$REPO/evidence/p13-1218/decode_battery_finalize.py
SO=$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx/lib/libmlx.so
PROMPT=$REPO/harness/battery/identity_prompt.txt
EXPECTED_SO=7f741814096164ab1883328c11882965
PER_FACE_BOUND=120
SESSION_BOUND=720
DRY_BUDGET_BYTES=12000000000
TMPDIR=${R29_TMPDIR-$BASE/tmp}
export TMPDIR
FACES="llama32-3b:mlx-community/Llama-3.2-3B-Instruct-4bit
phi4-mini:$HOME/models/Phi-4-mini-instruct-q8full
mistral-7b:mlx-community/Mistral-7B-Instruct-v0.3-4bit
llama31-8b:mlx-community/Llama-3.1-8B-Instruct-4bit
gemma-4-e4b:$HOME/models/gemma-4-e4b-it-4bit
qwen35-4b:$HOME/models/Qwen3.5-4B-4bit
nemotron-e4b:$HOME/models/Nemotron-3.5-Bolt-E4B-4bit"
if [ -z "${BOX_NAME:-}" ]; then echo "DECODE-ABORT BOX_NAME must come from the environment"; exit 1; fi
export BOX_NAME
if [ "${DRY:-0}" = "1" ]; then
    echo "DECODE-DRY py=$PY tool=$TOOL finalize=$FINALIZE out=$OUT repo=$REPO tmpdir=$TMPDIR reps=10 per_face_bound=$PER_FACE_BOUND session_bound=$SESSION_BOUND"
    md5sum "$TOOL" 2>/dev/null | awk '{print "DECODE-DRY tool_md5", $1}'
    md5sum "$FINALIZE" 2>/dev/null | awk '{print "DECODE-DRY finalize_md5", $1}'
    md5sum "$SO" 2>/dev/null | awk '{print "DECODE-DRY wheel_so_md5", $1}'
    dry_rc=0
    while IFS=: read -r face src; do
        case "$src" in
            /*) dir=$src ;;
            models/*) dir=$HOME/$src ;;
            *) cache=$HOME/.cache/huggingface/hub/models--${src//\//--}; dir=$(find "$cache/snapshots" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | head -1) ;;
        esac
        bytes=$(find -L "$dir" -name '*.safetensors' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {print s+0}')
        echo "DECODE-DRY face=$face command=\"env -u MLX_ROCM_DEQUANT_F32_PIN TMPDIR=$TMPDIR DB_REPS=10 DB_CHURN_STATE_LABEL=1 $PY $TOOL $face $src $OUT/raw\" weight_file_bytes=$bytes requested_allocation_bytes=$bytes budget_bytes=$DRY_BUDGET_BYTES"
        if [ "$bytes" -eq 0 ] || [ "$bytes" -gt "$DRY_BUDGET_BYTES" ]; then dry_rc=1; fi
    done <<FACES_EOF
$FACES
FACES_EOF
    echo "DECODE-DRY-BUDGET faces=7 budget_bytes=$DRY_BUDGET_BYTES rc=$dry_rc"
    echo "DECODE-DRY-DONE $(date -u +%H:%M:%S) rc=$dry_rc"
    exit "$dry_rc"
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then echo "DECODE-ABORT $OUT exists and is non-empty"; exit 1; fi
mkdir -p "$OUT/raw" "$TMPDIR"
SESSION_RAW=$OUT/raw/session.log
echo "DECODE-START $(date -u +%H:%M:%S) attempt=$ATTEMPT faces=7 reps=10 per_face_bound=$PER_FACE_BOUND session_bound=$SESSION_BOUND" > "$SESSION_RAW"
{
    echo "DECODE-TOOL-MD5 $(md5sum "$TOOL" | awk '{print $1}')"
    echo "DECODE-FINALIZE-MD5 $(md5sum "$FINALIZE" | awk '{print $1}')"
    echo "DECODE-WHEEL-SO-MD5 $(md5sum "$SO" | awk '{print $1}')"
    echo "DECODE-PROMPT-MD5 $(md5sum "$PROMPT" | awk '{print $1}')"
    echo "DECODE-CONFIG pin=default overrides=none churn_state_label=1 tmpdir=$TMPDIR box_name_source=environment"
} >> "$SESSION_RAW"
if [ "$(md5sum "$SO" | awk '{print $1}')" != "$EXPECTED_SO" ]; then echo "DECODE-ABORT wheel md5 mismatch" >> "$SESSION_RAW"; exit 1; fi
cd "$REPO" || exit 1
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then echo "DECODE-ABORT gpu.lock.1 held by another job" >> "$SESSION_RAW"; exit 1; fi
LOCKED=1
cleanup() { if [ "${LOCKED:-0}" = "1" ]; then flock -u 9; LOCKED=0; fi; }
trap cleanup EXIT
start_epoch=$(date +%s)
run_rc=0
while IFS=: read -r face src; do
    now=$(date +%s)
    elapsed=$((now-start_epoch))
    if [ "$elapsed" -ge $((SESSION_BOUND-20)) ]; then
        echo "DECODE-SESSION-STOP face=$face reason=session_bound elapsed_s=$elapsed" >> "$SESSION_RAW"
        run_rc=1
        break
    fi
    bound=$PER_FACE_BOUND
    remaining=$((SESSION_BOUND-elapsed))
    if [ "$remaining" -lt "$bound" ]; then bound=$remaining; fi
    if [ "$bound" -lt 1 ]; then run_rc=1; break; fi
    echo "DECODE-FACE-START $(date -u +%H:%M:%S) face=$face bound=$bound" >> "$SESSION_RAW"
    face_start=$(date +%s)
    env -u MLX_ROCM_DEQUANT_F32_PIN TMPDIR="$TMPDIR" DB_REPS=10 DB_CHURN_STATE_LABEL=1 timeout "$bound" "$PY" "$TOOL" "$face" "$src" "$OUT/raw" > "$OUT/raw/$face.log" 2>&1
    face_rc=$?
    echo "DECODE-FACE-DONE $(date -u +%H:%M:%S) face=$face rc=$face_rc elapsed_s=$(( $(date +%s)-face_start ))" >> "$SESSION_RAW"
    grep -a '^B-DECODE' "$OUT/raw/$face.log" >> "$SESSION_RAW" || true
    if [ "$face_rc" -ne 0 ]; then run_rc=1; fi
done <<FACES_EOF
$FACES
FACES_EOF
echo "DECODE-FACES-DONE $(date -u +%H:%M:%S) rc=$run_rc" >> "$SESSION_RAW"
python3 "$FINALIZE" "$OUT" "$HOME" "$BOX_NAME" "$TOOL" "$SO" "$PROMPT" "$run_rc" > "$OUT/raw/finalize.log" 2>&1
finalize_rc=$?
echo "DECODE-FINALIZE rc=$finalize_rc" >> "$SESSION_RAW"
if [ "$finalize_rc" -ne 0 ]; then run_rc=1; fi
if [ ! -s "$OUT/terminal.md" ]; then printf '# SEVEN-FACE DECODE BATTERY terminal\n\nRun failed rc=%d; see session.log and raw logs. No board read published.\n' "$run_rc" > "$OUT/terminal.md"; fi
echo "DECODE-DONE $(date -u +%H:%M:%S) rc=$run_rc" >> "$SESSION_RAW"
cleanup
trap - EXIT
exit "$run_rc"
