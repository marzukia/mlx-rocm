#!/bin/bash
# R264 paired ON/OFF reading-board runner. One attempt, eight sequential processes.
set -u
REPO=${REPO:?"REPO is required"}
OUT=${OUT:?"OUT is required"}
PY=${PY-$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/bin/python}
BOX_NAME=${BOX_NAME:-}
MODEL_SRC=${MODEL_SRC-$HOME/models/Phi-4-mini-instruct-q8full}
SO=$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx/lib/libmlx.so
GENERATE=$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx_lm/generate.py
CACHE=$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx_lm/models/cache.py
BOARD=$REPO/evidence/p13-1218/reading_board.py
BOARD_RUN=$REPO/evidence/p13-1218/reading_board_run.sh
BOARD_FINALIZE=$REPO/evidence/p13-1218/reading_board_finalize.py
WRAPPER=$REPO/scripts/r266_probe.py
R266_RUNNER=$(readlink -f "$0")
R266_FINALIZE=$REPO/scripts/r266_finalize.py
BRIEF=$REPO/evidence/p13-1218/briefs/r266.md
LOCK_PATH=${LOCK_PATH-/var/tmp/gpu.lock.1}
EXPECTED_SO=7f741814096164ab1883328c11882965
EXPECTED_GENERATE=b6d0fc6763a7cabedff830e8ea7ab1e7
EXPECTED_CACHE=b42ec192015b9ec61f8645eed49922f7
SPECS="l31s1on:llama31-8b:1:1
l31s1off:llama31-8b:1:0
l31s2on:llama31-8b:2:1
l31s2off:llama31-8b:2:0
mistrals1on:mistral-7b:1:1
mistrals1off:mistral-7b:1:0
mistrals2on:mistral-7b:2:1
mistrals2off:mistral-7b:2:0"
if [ -z "$BOX_NAME" ]; then
    echo "R266-ABORT BOX_NAME must come from the environment"
    exit 1
fi
export BOX_NAME TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1 RB_REPO="$REPO"
record_head=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || printf 'unknown')
check_tracked() {
    label=$1
    path=$2
    rel=$3
    runtime=$(md5sum "$path" 2>/dev/null | awk '{print $1}')
    tracked=$(git -C "$REPO" show "HEAD:$rel" 2>/dev/null | md5sum | awk '{print $1}')
    match=false
    if [ -n "$runtime" ] && [ "$runtime" = "$tracked" ]; then match=true; fi
    echo "R266-EXECUTED label=$label path=$path md5=$runtime tracked_md5=$tracked head=$record_head match=$match"
    if [ "$match" != true ]; then
        git -C "$REPO" diff HEAD -- "$rel" 2>/dev/null || true
    fi
    [ "$match" = true ]
}
# Use the tracked runner's absolute, models/, and HF-cache resolution.
resolve_model_dir() {
    local source=$1
    local cache
    case "$source" in
        /*) printf '%s\n' "$source" ;;
        models/*) printf '%s\n' "$HOME/$source" ;;
        *) cache="$HOME/.cache/huggingface/hub/models--${source//\//--}"
            find "$cache/snapshots" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | head -1
            ;;
    esac
}

if [ "${DRY:-0}" = "1" ]; then
    echo "R266-DRY repo=$REPO out=$OUT py=$PY model=$MODEL_SRC lock=$LOCK_PATH hard_stop=300 attempts=1"
    dry_rc=0
    probe_md5=$(md5sum "$WRAPPER" 2>/dev/null | awk '{print $1}')
    echo "R266-DRY PROBE path=$WRAPPER md5=$probe_md5"
    if [ ! -s "$WRAPPER" ] || [ -z "$probe_md5" ]; then dry_rc=1; fi
    for item in \
        "board:$BOARD:evidence/p13-1218/reading_board.py" \
        "board_run:$BOARD_RUN:evidence/p13-1218/reading_board_run.sh" \
        "board_finalize:$BOARD_FINALIZE:evidence/p13-1218/reading_board_finalize.py" \
        "wrapper:$WRAPPER:scripts/r266_probe.py" \
        "runner:$R266_RUNNER:scripts/r266_run.sh" \
        "finalizer:$R266_FINALIZE:scripts/r266_finalize.py" \
        "brief:$BRIEF:evidence/p13-1218/briefs/r266.md"; do
        IFS=: read -r label path rel <<< "$item"
        check_tracked "$label" "$path" "$rel" || dry_rc=1
    done
    if [ "$(md5sum "$SO" 2>/dev/null | awk '{print $1}')" != "$EXPECTED_SO" ]; then dry_rc=1; fi
    if [ "$(md5sum "$GENERATE" 2>/dev/null | awk '{print $1}')" != "$EXPECTED_GENERATE" ]; then dry_rc=1; fi
    if [ "$(md5sum "$CACHE" 2>/dev/null | awk '{print $1}')" != "$EXPECTED_CACHE" ]; then dry_rc=1; fi
    bytes=$(find -L "$MODEL_SRC" -name '*.safetensors' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {print s+0}')
    echo "R266-DRY model_weight_bytes=$bytes budget_bytes=12000000000"
    if [ "$bytes" -eq 0 ] || [ "$bytes" -gt 12000000000 ]; then dry_rc=1; fi
    while IFS=: read -r pid face session release; do
        case "$face" in
            llama31-8b) model_src=mlx-community/Llama-3.1-8B-Instruct-4bit ;;
            mistral-7b) model_src=mlx-community/Mistral-7B-Instruct-v0.3-4bit ;;
            *) model_src=$MODEL_SRC ;;
        esac
        dir=$(resolve_model_dir "$model_src")
        bytes=$(find -L "$dir" -name '*.safetensors' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {print s+0}')
        echo "R266-DRY PROCESS pid=$pid face=$face session=$session release=$release gen_tokens=0 model=$model_src resolved_path=$dir weight_file_bytes=$bytes"
        if [ "$bytes" -eq 0 ] || [ "$bytes" -gt 12000000000 ]; then dry_rc=1; fi
    done <<EOF
$SPECS
EOF
    echo "R266-DRY-DONE rc=$dry_rc"
    exit "$dry_rc"
fi
if [ -e "$OUT" ]; then
    echo "R266-ABORT OUT already exists; one attempt only"
    exit 1
fi
mkdir -p "$OUT"
SESSION_RAW=$OUT/session.log
EXECUTED_BLOCK=$OUT/executed.log
: > "$EXECUTED_BLOCK"
echo "R266-START $(date -u +%H:%M:%S) attempt=1 processes=8 hard_stop=300 model=llama31-8b,mistral-7b" > "$SESSION_RAW"
{
    echo "R266-BRIEF-MD5 $(md5sum "$BRIEF" | awk '{print $1}')"
    echo "R266-WHEEL-SO-MD5 $(md5sum "$SO" | awk '{print $1}')"
    echo "R266-GENERATE-PY-MD5 $(md5sum "$GENERATE" | awk '{print $1}')"
    echo "R266-CACHE-PY-MD5 $(md5sum "$CACHE" | awk '{print $1}')"
    echo "R266-CONFIG release=ON/OFF gen_tokens=0 reps=10 cold_excluded=1 churn_state_label=1 lock=$LOCK_PATH"
} >> "$SESSION_RAW"
if [ "$(md5sum "$SO" | awk '{print $1}')" != "$EXPECTED_SO" ] || [ "$(md5sum "$GENERATE" | awk '{print $1}')" != "$EXPECTED_GENERATE" ] || [ "$(md5sum "$CACHE" | awk '{print $1}')" != "$EXPECTED_CACHE" ]; then
    echo "R266-ABORT installed digest mismatch" >> "$SESSION_RAW"
    exit 1
fi
record_executed() {
    local line rc
    line=$(check_tracked "$@")
    rc=$?
    printf '%s\n' "$line" | tee -a "$EXECUTED_BLOCK" "$SESSION_RAW"
    return "$rc"
}
instrument_rc=0
for item in \
    "board:$BOARD:evidence/p13-1218/reading_board.py" \
    "board_run:$BOARD_RUN:evidence/p13-1218/reading_board_run.sh" \
    "board_finalize:$BOARD_FINALIZE:evidence/p13-1218/reading_board_finalize.py" \
    "wrapper:$WRAPPER:scripts/r266_probe.py" \
    "runner:$R266_RUNNER:scripts/r266_run.sh" \
    "finalizer:$R266_FINALIZE:scripts/r266_finalize.py" \
    "brief:$BRIEF:evidence/p13-1218/briefs/r266.md"; do
    IFS=: read -r label path rel <<< "$item"
    record_executed "$label" "$path" "$rel" || instrument_rc=1
done
if [ "$instrument_rc" -ne 0 ]; then
    echo "R266-ABORT tracked instrument mismatch head=$record_head" | tee -a "$EXECUTED_BLOCK" "$SESSION_RAW"
    exit 1
fi
cd "$REPO" || exit 1
exec 9>"$LOCK_PATH"
if ! flock -n 9; then
    echo "R266-ABORT $LOCK_PATH held by another job" >> "$SESSION_RAW"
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
while IFS=: read -r pid face session release; do
    now=$(date +%s)
    if [ $((now-start_epoch)) -ge 300 ]; then
        echo "R266-STOP pid=$pid reason=hard_stop" >> "$SESSION_RAW"
        run_rc=1
        break
    fi
    case "$face" in
        llama31-8b) model_src=mlx-community/Llama-3.1-8B-Instruct-4bit ;;
        mistral-7b) model_src=mlx-community/Mistral-7B-Instruct-v0.3-4bit ;;
        *) model_src=$MODEL_SRC ;;
    esac
    model_dir=$(resolve_model_dir "$model_src")
    mkdir -p "$OUT/$pid"
    : > "$OUT/$pid.log"
    cat "$EXECUTED_BLOCK" > "$OUT/$pid.log"
    echo "R266-PROCESS-START pid=$pid face=$face session=$session release=$release gen_tokens=0 model=$model_src resolved_path=$model_dir" | tee -a "$OUT/$pid.log" "$SESSION_RAW"
    R264_RELEASE="$release" R264_GEN_TOKENS=0 R264_PROCESS_ID="$pid" R264_ARM="${face}-s${session}-release${release}" \
        RB_REPO="$REPO" RB_REPS=10 RB_CHURN_STATE_LABEL=1 TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1 \
        timeout 60 "$PY" "$WRAPPER" "$face" "$model_dir" "$OUT/$pid" >> "$OUT/$pid.log" 2>&1
    face_rc=$?
    if [ -f "$OUT/$pid/$face.json" ]; then
        cp "$OUT/$pid/$face.json" "$OUT/$pid.json"
    fi
    complete=0
    if [ -f "$OUT/$pid.json" ]; then
        complete=$(python3 -c 'import json,sys; print(1 if json.load(open(sys.argv[1])).get("complete") else 0)' "$OUT/$pid.json" 2>/dev/null || echo 0)
    fi
    echo "R266-PROCESS-DONE pid=$pid rc=$face_rc complete=$complete" | tee -a "$OUT/$pid.log" "$SESSION_RAW"
    grep -a '^B-RB' "$OUT/$pid.log" >> "$SESSION_RAW" || true
    if [ "$face_rc" -ne 0 ] || [ "$complete" != 1 ]; then
        run_rc=1
        if [ "$release" = 0 ]; then break; fi
    fi
done <<EOF
$SPECS
EOF
end_epoch=$(date +%s)
elapsed=$((end_epoch-start_epoch))
echo "R266-DONE $(date -u +%H:%M:%S) active_card_elapsed_s=$elapsed run_rc=$run_rc" >> "$SESSION_RAW"
python3 "$R266_FINALIZE" "$OUT" "$run_rc" > "$OUT/finalize.log" 2>&1
finalize_rc=$?
if [ "$finalize_rc" -ne 0 ]; then run_rc=1; fi
cleanup
trap - EXIT
exit "$run_rc"
