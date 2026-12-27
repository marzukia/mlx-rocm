#!/bin/bash
# R309 merged-wheel seven-face prefill board; one process per face and one GPU holder.
set -u
ATTEMPT=${ATTEMPT-1}
export ATTEMPT
TOOL_DIR=${TOOL_DIR:-/var/tmp/r427-tools}
REPO=${REPO:-/var/tmp/r424-lane3}
DEP=${DEP:-/var/tmp/r424-python3}
OUT=${OUT:-/var/tmp/r427-board-output}
PY=${PY:-$HOME/.venvs/mlx-rocm-p13/bin/python}
TOOL=$TOOL_DIR/r427_board.py
FINALIZE=$TOOL_DIR/r309_board_finalize.py
RUNNER=$(readlink -f "$0")
SO=$REPO/python/mlx/lib/libmlx.so
PROMPT=$REPO/harness/battery/identity_prompt.txt
GENERATE=$DEP/mlx_lm/generate.py
CACHE=$DEP/mlx_lm/models/cache.py
EXPECTED_SO=bcef4da3ccaaac8b82aa09d71307c2d0
EXPECTED_GENERATE=4ad7ae0aa223e98f799cccc0f0149a0f
EXPECTED_CACHE=b42ec192015b9ec61f8645eed49922f7
EXPECTED_SOURCE_HEAD=88bccd9fb5fd575242236bd992eeb91e15114faf
LOCK_PATH=/var/tmp/gpu.lock.1
PER_FACE_BOUND=${PER_FACE_BOUND:-120}
SESSION_BOUND=${SESSION_BOUND:-900}
DRY_BUDGET_BYTES=12000000000
TRACKED_MANIFEST=${TRACKED_MANIFEST:-$TOOL_DIR/tracked.md5}
BOX_NAME=${BOX_NAME:-thebox}
FACES="phi4-mini:$HOME/models/Phi-4-mini-instruct-q8full
gemma-4-e4b:$HOME/models/gemma-4-e4b-it-4bit
llama31-8b:mlx-community/Llama-3.1-8B-Instruct-4bit
nemotron-e4b:$HOME/models/Nemotron-3.5-Bolt-E4B-4bit
qwen35-4b:$HOME/models/Qwen3.5-4B-4bit
llama32-3b:mlx-community/Llama-3.2-3B-Instruct-4bit
mistral-7b:mlx-community/Mistral-7B-Instruct-v0.3-4bit"
export BOX_NAME TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$REPO/python:$DEP:$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages"
export RB_REPO="$REPO" R309_REPS=11 R309_SOURCE_HEAD=$EXPECTED_SOURCE_HEAD R309_EXPECTED_SO_MD5=$EXPECTED_SO R427_OUTPUT_GATE=1
export R309_RECORD_HEAD=${R309_RECORD_HEAD:-unknown} RB_CHURN_STATE_LABEL=1
export MLX_ROCM_PREFILL_CACHE_RELEASE=0
source_head=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || printf 'unknown')
record_head=$R309_RECORD_HEAD
MLX_VERSION=$("$PY" -c 'import mlx.core as mx; print(mx.__version__)' 2>/dev/null || printf 'unknown')
export R309_MLX_VERSION="$MLX_VERSION"
check_tracked() {
    label=$1
    path=$2
    rel=$3
    prefix=$4
    runtime=$(md5sum "$path" 2>/dev/null | awk '{print $1}')
    tracked=$(awk -v p="$rel" '$1 == p {print $2}' "$TRACKED_MANIFEST" 2>/dev/null)
    match=false
    if [ -n "$runtime" ] && [ "$runtime" = "$tracked" ]; then match=true; fi
    echo "$prefix label=$label path=$path md5=$runtime tracked_md5=$tracked record_head=$record_head match=$match"
    [ "$match" = true ]
}
if [ "$source_head" != "$EXPECTED_SOURCE_HEAD" ]; then
    echo "R309-ABORT source_head=$source_head expected=$EXPECTED_SOURCE_HEAD"
    exit 2
fi
if [ "${DRY:-0}" = "1" ]; then
    echo "R309-DRY py=$PY tool=$TOOL finalize=$FINALIZE runner=$RUNNER out=$OUT repo=$REPO source_head=$source_head record_head=$record_head mlx_version=$MLX_VERSION"
    echo "R309-DRY wheel_so_md5=$(md5sum "$SO" 2>/dev/null | awk '{print $1}') generate_py_md5=$(md5sum "$GENERATE" 2>/dev/null | awk '{print $1}') cache_py_md5=$(md5sum "$CACHE" 2>/dev/null | awk '{print $1}')"
    echo "R309-DRY tmpdir=$TMPDIR filesystem=$(df -T /var/tmp | awk 'NR==2 {print $2}') reps=11 cold_excluded=1 steady_reps=10 per_face_bound=$PER_FACE_BOUND session_bound=$SESSION_BOUND"
    dry_rc=0
    if [ "$(md5sum "$SO" 2>/dev/null | awk '{print $1}')" != "$EXPECTED_SO" ]; then dry_rc=1; fi
    if [ "$(md5sum "$GENERATE" 2>/dev/null | awk '{print $1}')" != "$EXPECTED_GENERATE" ]; then dry_rc=1; fi
    if [ "$(md5sum "$CACHE" 2>/dev/null | awk '{print $1}')" != "$EXPECTED_CACHE" ]; then dry_rc=1; fi
    check_tracked runner "$RUNNER" evidence/p13-1218/r309-merged-wheel-board/scripts/r309_board_run.sh R309-DRY-EXECUTED || dry_rc=1
    check_tracked probe "$TOOL" evidence/p13-1218/r309-merged-wheel-board/scripts/r309_board.py R309-DRY-EXECUTED || dry_rc=1
    check_tracked finalizer "$FINALIZE" evidence/p13-1218/r309-merged-wheel-board/scripts/r309_board_finalize.py R309-DRY-EXECUTED || dry_rc=1
    while IFS=: read -r face src; do
        case "$src" in
            /*) dir=$src ;;
            models/*) dir=$HOME/$src ;;
            *) cache=$HOME/.cache/huggingface/hub/models--${src//\//--}; dir=$(find "$cache/snapshots" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | head -1) ;;
        esac
        bytes=$(find -L "$dir" -name '*.safetensors' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {print s+0}')
        echo "R309-DRY face=$face command=\"$PY $TOOL $face $src $OUT/raw\" weight_file_bytes=$bytes budget_bytes=$DRY_BUDGET_BYTES"
        if [ "$bytes" -eq 0 ] || [ "$bytes" -gt "$DRY_BUDGET_BYTES" ]; then dry_rc=1; fi
    done <<FACES_EOF
$FACES
FACES_EOF
    echo "R309-DRY-BUDGET faces=7 budget_bytes=$DRY_BUDGET_BYTES rc=$dry_rc"
    echo "R309-DRY-DONE iso=$(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$dry_rc"
    exit "$dry_rc"
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "R309-ABORT $OUT exists and is non-empty"
    exit 3
fi
mkdir -p "$OUT/raw"
SESSION_RAW=$OUT/raw/session.log
echo "R309-SESSION-START iso=$(date -u +%Y-%m-%dT%H:%M:%SZ) attempt=$ATTEMPT faces=7 reps=11 cold_excluded=1 steady_reps=10 per_face_bound=$PER_FACE_BOUND session_bound=$SESSION_BOUND" > "$SESSION_RAW"
{
    echo "RB-START $(date -u +%H:%M:%S) attempt=$ATTEMPT faces=7 reps=11 cold_excluded=1 steady_reps=10 per_face_bound=$PER_FACE_BOUND session_bound=$SESSION_BOUND release=0 gen_tokens=0"
    echo "RB-TOOL-MD5 $(md5sum "$TOOL" | awk '{print $1}')"
    echo "RB-FINALIZE-MD5 $(md5sum "$FINALIZE" | awk '{print $1}')"
    echo "RB-RUNNER-MD5 $(md5sum "$RUNNER" | awk '{print $1}')"
    echo "RB-WHEEL-SO-MD5 $(md5sum "$SO" | awk '{print $1}')"
    echo "RB-GENERATE-PY-MD5 $(md5sum "$GENERATE" | awk '{print $1}')"
    echo "RB-CACHE-PY-MD5 $(md5sum "$CACHE" | awk '{print $1}')"
    echo "RB-PROMPT-MD5 $(md5sum "$PROMPT" | awk '{print $1}')"
    echo "RB-CONFIG overrides=MLX_ROCM_PREFILL_CACHE_RELEASE=0 gen_tokens=0 source_head=$source_head record_head=$record_head mlx_version=$MLX_VERSION tmpdir=$TMPDIR lock=$LOCK_PATH"
} >> "$SESSION_RAW"
if [ "$(md5sum "$SO" | awk '{print $1}')" != "$EXPECTED_SO" ] || [ "$(md5sum "$GENERATE" | awk '{print $1}')" != "$EXPECTED_GENERATE" ] || [ "$(md5sum "$CACHE" | awk '{print $1}')" != "$EXPECTED_CACHE" ]; then
    echo "R309-ABORT installed digest mismatch" >> "$SESSION_RAW"
    exit 4
fi
EXECUTED_BLOCK=$OUT/raw/executed.log
: > "$EXECUTED_BLOCK"
record_executed() {
    line=$(check_tracked "$@")
    rc=$?
    printf '%s\n' "$line" | tee -a "$EXECUTED_BLOCK" "$SESSION_RAW"
    return "$rc"
}
instrument_rc=0
record_executed runner "$RUNNER" evidence/p13-1218/r309-merged-wheel-board/scripts/r309_board_run.sh R309-EXECUTED || instrument_rc=1
record_executed probe "$TOOL" evidence/p13-1218/r309-merged-wheel-board/scripts/r309_board.py R309-EXECUTED || instrument_rc=1
record_executed finalizer "$FINALIZE" evidence/p13-1218/r309-merged-wheel-board/scripts/r309_board_finalize.py R309-EXECUTED || instrument_rc=1
{
    echo "R309-INSTALLED label=generate_py path=$GENERATE md5=$(md5sum "$GENERATE" | awk '{print $1}') expected=$EXPECTED_GENERATE"
    echo "R309-INSTALLED label=cache_py path=$CACHE md5=$(md5sum "$CACHE" | awk '{print $1}') expected=$EXPECTED_CACHE"
} | tee -a "$EXECUTED_BLOCK" "$SESSION_RAW"
if [ "$instrument_rc" -ne 0 ]; then
    echo "R309-ABORT tracked instrument mismatch record_head=$record_head" | tee -a "$EXECUTED_BLOCK" "$SESSION_RAW"
    exit 5
fi
cd "$REPO" || exit 6
exec 9>>"$LOCK_PATH"
if ! flock -n 9; then
    echo "R309-ABORT $LOCK_PATH held by another job" >> "$SESSION_RAW"
    exit 7
fi
printf '%s\n' 'r309-merged-wheel-board' >&9
LOCKED=1
cleanup() {
    if [ "${LOCKED:-0}" = "1" ]; then
        flock -u 9
        LOCKED=0
    fi
}
trap cleanup EXIT
run_rc=0
start_epoch=$(date +%s)
while IFS=: read -r face src; do
    now=$(date +%s)
    elapsed=$((now-start_epoch))
    if [ "$elapsed" -ge $((SESSION_BOUND-20)) ]; then
        echo "R309-SESSION-STOP iso=$(date -u +%Y-%m-%dT%H:%M:%SZ) face=$face reason=session_bound elapsed_s=$elapsed" >> "$SESSION_RAW"
        run_rc=1
        break
    fi
    bound=$PER_FACE_BOUND
    remaining=$((SESSION_BOUND-elapsed))
    if [ "$remaining" -lt "$bound" ]; then bound=$remaining; fi
    if [ "$bound" -lt 1 ]; then run_rc=1; break; fi
    echo "RB-FACE-START $(date -u +%H:%M:%S) iso=$(date -u +%Y-%m-%dT%H:%M:%SZ) face=$face bound=$bound" >> "$SESSION_RAW"
    : > "$OUT/raw/$face.log"
    echo "R309-FACE-LOG-START iso=$(date -u +%Y-%m-%dT%H:%M:%SZ) face=$face" >> "$OUT/raw/$face.log"
    cat "$EXECUTED_BLOCK" >> "$OUT/raw/$face.log"
    timeout "$bound" "$PY" "$TOOL" "$face" "$src" "$OUT/raw" >> "$OUT/raw/$face.log" 2>&1
    face_rc=$?
    echo "R309-FACE-LOG-DONE iso=$(date -u +%Y-%m-%dT%H:%M:%SZ) face=$face rc=$face_rc" >> "$OUT/raw/$face.log"
    echo "RB-FACE-DONE $(date -u +%H:%M:%S) iso=$(date -u +%Y-%m-%dT%H:%M:%SZ) face=$face rc=$face_rc elapsed_s=$(( $(date +%s)-now ))" >> "$SESSION_RAW"
    grep -a '^B-RB' "$OUT/raw/$face.log" >> "$SESSION_RAW" || true
    if [ "$face_rc" -ne 0 ]; then run_rc=1; fi
done <<FACES_EOF
$FACES
FACES_EOF
echo "R309-FACES-DONE iso=$(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$run_rc" >> "$SESSION_RAW"
python3 "$FINALIZE" "$OUT" "$HOME" "$BOX_NAME" "$TOOL" "$SO" "$PROMPT" "$run_rc" > "$OUT/raw/finalize.log" 2>&1
finalize_rc=$?
echo "R309-FINALIZE iso=$(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$finalize_rc" >> "$SESSION_RAW"
if [ "$finalize_rc" -ne 0 ]; then run_rc=1; fi
if [ ! -s "$OUT/terminal.md" ]; then
    printf '# R309 merged-wheel board terminal\n\nRun failed rc=%d; see session.log and raw logs. No board read published.\n' "$run_rc" > "$OUT/terminal.md"
fi
echo "R309-SESSION-DONE iso=$(date -u +%Y-%m-%dT%H:%M:%SZ) active_card_elapsed_s=$(( $(date +%s)-start_epoch )) rc=$run_rc" >> "$SESSION_RAW"
echo "RB-DONE $(date -u +%H:%M:%S) rc=$run_rc" >> "$SESSION_RAW"
cleanup
trap - EXIT
exit "$run_rc"
