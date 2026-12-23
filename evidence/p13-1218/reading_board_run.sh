#!/bin/bash
# Seven-face release-off reading-leg board on the accepted wheel; one process per face.
set -u
ATTEMPT=${ATTEMPT-1}
export ATTEMPT
BASE=${BASE-/tmp/p132b}
OUT=${OUT-$BASE/lpxb$ATTEMPT}
REPO=${REPO-$HOME/mlx-rocm}
PY=${PY-$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/bin/python}
TOOL=$REPO/evidence/p13-1218/reading_board.py
FINALIZE=$REPO/evidence/p13-1218/reading_board_finalize.py
RUNNER=$(readlink -f "$0")
SO=$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx/lib/libmlx.so
PROMPT=$REPO/harness/battery/identity_prompt.txt
GENERATE=$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx_lm/generate.py
CACHE=$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx_lm/models/cache.py
EXPECTED_SO=7f741814096164ab1883328c11882965
EXPECTED_GENERATE=b6d0fc6763a7cabedff830e8ea7ab1e7
EXPECTED_CACHE=b42ec192015b9ec61f8645eed49922f7
LOCK_PATH=${LOCK_PATH-/var/tmp/gpu.lock.1}
PER_FACE_BOUND=${PER_FACE_BOUND-60}
SESSION_BOUND=${SESSION_BOUND-240}
DRY_BUDGET_BYTES=${DRY_BUDGET_BYTES-12000000000}
FACES="phi4-mini:$HOME/models/Phi-4-mini-instruct-q8full
gemma-4-e4b:$HOME/models/gemma-4-e4b-it-4bit
llama31-8b:mlx-community/Llama-3.1-8B-Instruct-4bit
nemotron-e4b:$HOME/models/Nemotron-3.5-Bolt-E4B-4bit
qwen35-4b:$HOME/models/Qwen3.5-4B-4bit
llama32-3b:mlx-community/Llama-3.2-3B-Instruct-4bit
mistral-7b:mlx-community/Mistral-7B-Instruct-v0.3-4bit"
if [ -z "${BOX_NAME:-}" ]; then
    echo "RB-ABORT BOX_NAME must come from the environment"
    exit 1
fi
export BOX_NAME
export TMPDIR=/var/tmp
export PYTHONDONTWRITEBYTECODE=1
export RB_REPO="$REPO"
export MLX_ROCM_PREFILL_CACHE_RELEASE=0
record_head=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || printf 'unknown')
check_tracked() {
    label=$1
    path=$2
    rel=$3
    prefix=$4
    runtime=$(md5sum "$path" 2>/dev/null | awk '{print $1}')
    tracked=$(git -C "$REPO" show "HEAD:$rel" 2>/dev/null | md5sum | awk '{print $1}')
    match=false
    if [ -n "$runtime" ] && [ "$runtime" = "$tracked" ]; then
        match=true
    fi
    echo "$prefix label=$label path=$path md5=$runtime tracked_md5=$tracked head=$record_head match=$match"
    [ "$match" = true ]
}
if [ "${DRY:-0}" = "1" ]; then
    echo "RB-DRY py=$PY tool=$TOOL finalize=$FINALIZE runner=$RUNNER out=$OUT repo=$REPO release=0 gen_tokens=0 lock=$LOCK_PATH overrides=MLX_ROCM_PREFILL_CACHE_RELEASE=0 per_face_bound=$PER_FACE_BOUND session_bound=$SESSION_BOUND"
    md5sum "$SO" 2>/dev/null | awk '{print "RB-DRY wheel_so_md5", $1}'
    md5sum "$GENERATE" 2>/dev/null | awk '{print "RB-DRY generate_py_md5", $1}'
    md5sum "$CACHE" 2>/dev/null | awk '{print "RB-DRY cache_py_md5", $1}'
    dry_rc=0
    if [ "$(md5sum "$SO" 2>/dev/null | awk '{print $1}')" != "$EXPECTED_SO" ]; then dry_rc=1; fi
    if [ "$(md5sum "$GENERATE" 2>/dev/null | awk '{print $1}')" != "$EXPECTED_GENERATE" ]; then dry_rc=1; fi
    if [ "$(md5sum "$CACHE" 2>/dev/null | awk '{print $1}')" != "$EXPECTED_CACHE" ]; then dry_rc=1; fi
    check_tracked runner "$RUNNER" evidence/p13-1218/reading_board_run.sh RB-DRY-EXECUTED || dry_rc=1
    check_tracked probe "$TOOL" evidence/p13-1218/reading_board.py RB-DRY-EXECUTED || dry_rc=1
    check_tracked finalizer "$FINALIZE" evidence/p13-1218/reading_board_finalize.py RB-DRY-EXECUTED || dry_rc=1
    while IFS=: read -r face src; do
        case "$src" in
            /*) dir=$src ;;
            models/*) dir=$HOME/$src ;;
            *) cache=$HOME/.cache/huggingface/hub/models--${src//\//--}; dir=$(find "$cache/snapshots" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | head -1) ;;
        esac
        bytes=$(find -L "$dir" -name '*.safetensors' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {print s+0}')
        echo "RB-DRY face=$face command=\"$PY $TOOL $face $src $OUT/raw\" weight_file_bytes=$bytes budget_bytes=$DRY_BUDGET_BYTES"
        if [ "$bytes" -eq 0 ] || [ "$bytes" -gt "$DRY_BUDGET_BYTES" ]; then dry_rc=1; fi
    done <<FACES_EOF
$FACES
FACES_EOF
    echo "RB-DRY-BUDGET faces=7 budget_bytes=$DRY_BUDGET_BYTES rc=$dry_rc"
    echo "RB-DRY-DONE $(date -u +%H:%M:%S)"
    exit "$dry_rc"
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "RB-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT/raw"
SESSION_RAW=$OUT/raw/session.log
echo "RB-START $(date -u +%H:%M:%S) attempt=$ATTEMPT faces=7 reps=10 per_face_bound=$PER_FACE_BOUND session_bound=$SESSION_BOUND release=0 gen_tokens=0" > "$SESSION_RAW"
{
    echo "RB-TOOL-MD5 $(md5sum "$TOOL" | awk '{print $1}')"
    echo "RB-FINALIZE-MD5 $(md5sum "$FINALIZE" | awk '{print $1}')"
    echo "RB-RUNNER-MD5 $(md5sum "$RUNNER" | awk '{print $1}')"
    echo "RB-WHEEL-SO-MD5 $(md5sum "$SO" | awk '{print $1}')"
    echo "RB-GENERATE-PY-MD5 $(md5sum "$GENERATE" | awk '{print $1}')"
    echo "RB-CACHE-PY-MD5 $(md5sum "$CACHE" | awk '{print $1}')"
    echo "RB-PROMPT-MD5 $(md5sum "$PROMPT" | awk '{print $1}')"
    echo "RB-CONFIG overrides=MLX_ROCM_PREFILL_CACHE_RELEASE=0 gen_tokens=0 box_name_source=environment lock=$LOCK_PATH"
} >> "$SESSION_RAW"
if [ "$(md5sum "$SO" | awk '{print $1}')" != "$EXPECTED_SO" ] || [ "$(md5sum "$GENERATE" | awk '{print $1}')" != "$EXPECTED_GENERATE" ] || [ "$(md5sum "$CACHE" | awk '{print $1}')" != "$EXPECTED_CACHE" ]; then
    echo "RB-ABORT installed digest mismatch" >> "$SESSION_RAW"
    exit 1
fi
EXECUTED_BLOCK=$OUT/raw/executed.log
: > "$EXECUTED_BLOCK"
record_executed() {
    local line rc
    line=$(check_tracked "$@")
    rc=$?
    printf '%s\n' "$line" | tee -a "$EXECUTED_BLOCK" "$SESSION_RAW"
    return "$rc"
}
instrument_rc=0
record_executed runner "$RUNNER" evidence/p13-1218/reading_board_run.sh RB-EXECUTED || instrument_rc=1
record_executed probe "$TOOL" evidence/p13-1218/reading_board.py RB-EXECUTED || instrument_rc=1
record_executed finalizer "$FINALIZE" evidence/p13-1218/reading_board_finalize.py RB-EXECUTED || instrument_rc=1
{
    echo "RB-INSTALLED label=generate_py path=$GENERATE md5=$(md5sum "$GENERATE" | awk '{print $1}') expected=$EXPECTED_GENERATE"
    echo "RB-INSTALLED label=cache_py path=$CACHE md5=$(md5sum "$CACHE" | awk '{print $1}') expected=$EXPECTED_CACHE"
} | tee -a "$EXECUTED_BLOCK" "$SESSION_RAW"
if [ "$instrument_rc" -ne 0 ]; then
    echo "RB-ABORT tracked instrument mismatch head=$record_head" | tee -a "$EXECUTED_BLOCK" "$SESSION_RAW"
    exit 1
fi
cd "$REPO" || exit 1
exec 9>"$LOCK_PATH"
if ! flock -n 9; then
    echo "RB-ABORT $LOCK_PATH held by another job" >> "$SESSION_RAW"
    exit 1
fi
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
    if [ $((now-start_epoch)) -ge $((SESSION_BOUND-20)) ]; then
        echo "RB-SESSION-STOP face=$face reason=session_bound" >> "$SESSION_RAW"
        run_rc=1
        break
    fi
    echo "RB-FACE-START $(date -u +%H:%M:%S) face=$face" >> "$SESSION_RAW"
    : > "$OUT/raw/$face.log"
    cat "$EXECUTED_BLOCK" > "$OUT/raw/$face.log"
    timeout "$PER_FACE_BOUND" "$PY" "$TOOL" "$face" "$src" "$OUT/raw" >> "$OUT/raw/$face.log" 2>&1
    face_rc=$?
    echo "RB-FACE-DONE $(date -u +%H:%M:%S) face=$face rc=$face_rc" >> "$SESSION_RAW"
    grep -a '^B-RB' "$OUT/raw/$face.log" >> "$SESSION_RAW" || true
    if [ "$face_rc" -ne 0 ]; then run_rc=1; fi
done <<FACES_EOF
$FACES
FACES_EOF
echo "RB-FACES-DONE $(date -u +%H:%M:%S) rc=$run_rc" >> "$SESSION_RAW"
python3 "$FINALIZE" "$OUT" "$HOME" "$BOX_NAME" "$TOOL" "$SO" "$PROMPT" "$run_rc" > "$OUT/raw/finalize.log" 2>&1
finalize_rc=$?
echo "RB-FINALIZE rc=$finalize_rc" >> "$SESSION_RAW"
if [ "$finalize_rc" -ne 0 ]; then run_rc=1; fi
if [ ! -s "$OUT/terminal.md" ]; then
    printf '# READING-LEG BOARD terminal\n\nRun failed rc=%d; see session.log and raw logs. No board read published.\n' "$run_rc" > "$OUT/terminal.md"
fi
echo "RB-DONE $(date -u +%H:%M:%S) rc=$run_rc" >> "$SESSION_RAW"
cleanup
trap - EXIT
exit "$run_rc"
