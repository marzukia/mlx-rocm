#!/bin/bash
# R268 seven-face shipping-build board plus one gen8 identity arm.
set -u
REPO=${REPO:?"REPO is required"}
OUT=${OUT:?"OUT is required"}
PY=${PY:-$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/bin/python}
BOX_NAME=${BOX_NAME:-}
MODEL_SRC=${MODEL_SRC:-$HOME/models/Phi-4-mini-instruct-q8full}
SHIPPING_PYROOT=${SHIPPING_PYROOT:-/var/tmp/r230-lane/python}
SHIPPING_SO=$SHIPPING_PYROOT/mlx/lib/libmlx.so
GENERATE=${GENERATE:-$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx_lm/generate.py}
CACHE=${CACHE:-$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx_lm/models/cache.py}
BOARD=$REPO/evidence/p13-1218/reading_board.py
BOARD_RUN=$REPO/evidence/p13-1218/reading_board_run.sh
BOARD_FINALIZE=$REPO/evidence/p13-1218/reading_board_finalize.py
WRAPPER=$REPO/scripts/r267_probe.py
R268_RUNNER=$(readlink -f "$0")
R268_FINALIZE=$REPO/scripts/r268_finalize.py
HOST_DEVICE_PROBE=$REPO/scripts/host_device_probe.py
BRIEF=$REPO/evidence/p13-1218/briefs/r268-shipping-board.md
LOCK_PATH=${LOCK_PATH-/var/tmp/gpu.lock.1}
EXPECTED_SO=2c9dfd4e5611b5defd39e3d745d4c95d
EXPECTED_GENERATE=b6d0fc6763a7cabedff830e8ea7ab1e7
EXPECTED_CACHE=b42ec192015b9ec61f8645eed49922f7
SPECS="phi4:phi4-mini:0
gemma:gemma-4-e4b:0
llama31:llama31-8b:0
llama32:llama32-3b:0
mistral:mistral-7b:0
nemotron:nemotron-e4b:0
qwen35:qwen35-4b:0
phi4gen8:phi4-mini:8"
if [ -z "$BOX_NAME" ]; then
    echo "R268-ABORT BOX_NAME must come from the environment"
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
    echo "R268-EXECUTED label=$label path=$path md5=$runtime tracked_md5=$tracked head=$record_head match=$match"
    [ "$match" = true ]
}
model_for_face() {
    case "$1" in
        phi4-mini) printf '%s\n' "$MODEL_SRC" ;;
        gemma-4-e4b) printf '%s\n' "$HOME/models/gemma-4-e4b-it-4bit" ;;
        llama31-8b) printf '%s\n' 'mlx-community/Llama-3.1-8B-Instruct-4bit' ;;
        llama32-3b) printf '%s\n' 'mlx-community/Llama-3.2-3B-Instruct-4bit' ;;
        mistral-7b) printf '%s\n' 'mlx-community/Mistral-7B-Instruct-v0.3-4bit' ;;
        nemotron-e4b) printf '%s\n' "$HOME/models/Nemotron-3.5-Bolt-E4B-4bit" ;;
        qwen35-4b) printf '%s\n' "$HOME/models/Qwen3.5-4B-4bit" ;;
        *) return 1 ;;
    esac
}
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
instrument_items() {
    printf '%s\n' \
        "board:$BOARD:evidence/p13-1218/reading_board.py" \
        "board_run:$BOARD_RUN:evidence/p13-1218/reading_board_run.sh" \
        "board_finalize:$BOARD_FINALIZE:evidence/p13-1218/reading_board_finalize.py" \
        "wrapper:$WRAPPER:scripts/r267_probe.py" \
        "r267_runner:$REPO/scripts/r267_run.sh:scripts/r267_run.sh" \
        "r267_finalizer:$REPO/scripts/r267_finalize.py:scripts/r267_finalize.py" \
        "runner:$R268_RUNNER:scripts/r268_run.sh" \
        "finalizer:$R268_FINALIZE:scripts/r268_finalize.py" \
        "host_device_probe:$HOST_DEVICE_PROBE:scripts/host_device_probe.py" \
        "brief:$BRIEF:evidence/p13-1218/briefs/r268-shipping-board.md"
}
if [ "${DRY:-0}" = "1" ]; then
    echo "R268-DRY repo=$REPO out=$OUT py=$PY shipping_pyroot=$SHIPPING_PYROOT lock=$LOCK_PATH hard_stop=300 attempts=1"
    dry_rc=0
    if ! python3 "$HOST_DEVICE_PROBE"; then dry_rc=1; fi
    while IFS=: read -r label path rel; do
        check_tracked "$label" "$path" "$rel" || dry_rc=1
    done < <(instrument_items)
    if [ "$(md5sum "$SHIPPING_SO" 2>/dev/null | awk '{print $1}')" != "$EXPECTED_SO" ]; then dry_rc=1; fi
    if [ "$(md5sum "$GENERATE" 2>/dev/null | awk '{print $1}')" != "$EXPECTED_GENERATE" ]; then dry_rc=1; fi
    if [ "$(md5sum "$CACHE" 2>/dev/null | awk '{print $1}')" != "$EXPECTED_CACHE" ]; then dry_rc=1; fi
    echo "R268-DRY WHEEL path=$SHIPPING_SO md5=$(md5sum "$SHIPPING_SO" 2>/dev/null | awk '{print $1}')"
    echo "R268-DRY PROBE path=$WRAPPER md5=$(md5sum "$WRAPPER" 2>/dev/null | awk '{print $1}')"
    while IFS=: read -r pid face gen; do
        model_src=$(model_for_face "$face")
        dir=$(resolve_model_dir "$model_src")
        bytes=$(find -L "$dir" -name '*.safetensors' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {print s+0}')
        echo "R268-DRY PROCESS pid=$pid face=$face gen_tokens=$gen resolved_path=$dir weight_file_bytes=$bytes wheel_md5=$EXPECTED_SO"
        if [ "$bytes" -eq 0 ] || [ "$bytes" -gt 12000000000 ]; then dry_rc=1; fi
    done <<EOF
$SPECS
EOF
    echo "R268-DRY-DONE rc=$dry_rc"
    exit "$dry_rc"
fi
if [ -e "$OUT" ]; then
    echo "R268-ABORT OUT already exists; one attempt only"
    exit 1
fi
mkdir -p "$OUT"
SESSION_RAW=$OUT/session.log
EXECUTED_BLOCK=$OUT/executed.log
: > "$EXECUTED_BLOCK"
: > "$SESSION_RAW"
if ! python3 "$HOST_DEVICE_PROBE" > "$OUT/probe.log" 2>&1; then
    cat "$OUT/probe.log" | tee -a "$SESSION_RAW"
    echo "R268-ABORT host_device_probe" | tee -a "$SESSION_RAW"
    exit 1
fi
cat "$OUT/probe.log" | tee -a "$SESSION_RAW" "$EXECUTED_BLOCK"
echo "R268-START $(date -u +%H:%M:%S) attempt=1 processes=8 hard_stop=300 shipping=2c9dfd4e" >> "$SESSION_RAW"
{
    echo "R268-BRIEF-MD5 $(md5sum "$BRIEF" | awk '{print $1}')"
    echo "R268-WHEEL-SO-MD5 $(md5sum "$SHIPPING_SO" | awk '{print $1}')"
    echo "R268-GENERATE-PY-MD5 $(md5sum "$GENERATE" | awk '{print $1}')"
    echo "R268-CACHE-PY-MD5 $(md5sum "$CACHE" | awk '{print $1}')"
    echo "R268-CONFIG release=0 gen_tokens=0/8 reps=10 cold_excluded=1 lock=$LOCK_PATH"
} >> "$SESSION_RAW"
if [ "$(md5sum "$SHIPPING_SO" | awk '{print $1}')" != "$EXPECTED_SO" ] || [ "$(md5sum "$GENERATE" | awk '{print $1}')" != "$EXPECTED_GENERATE" ] || [ "$(md5sum "$CACHE" | awk '{print $1}')" != "$EXPECTED_CACHE" ]; then
    echo "R268-ABORT installed digest mismatch" >> "$SESSION_RAW"
    exit 1
fi
instrument_rc=0
while IFS=: read -r label path rel; do
    line=$(check_tracked "$label" "$path" "$rel")
    rc=$?
    printf '%s\n' "$line" | tee -a "$EXECUTED_BLOCK" "$SESSION_RAW"
    if [ "$rc" -ne 0 ]; then instrument_rc=1; fi
done < <(instrument_items)
if [ "$instrument_rc" -ne 0 ]; then
    echo "R268-ABORT tracked instrument mismatch head=$record_head" | tee -a "$EXECUTED_BLOCK" "$SESSION_RAW"
    exit 1
fi
cd "$REPO" || exit 1
exec 9>"$LOCK_PATH"
if ! flock -n 9; then
    echo "R268-ABORT $LOCK_PATH held by another job" >> "$SESSION_RAW"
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
while IFS=: read -r pid face gen; do
    now=$(date +%s)
    if [ $((now-start_epoch)) -ge 300 ]; then
        echo "R268-STOP pid=$pid reason=hard_stop" >> "$SESSION_RAW"
        run_rc=1
        break
    fi
    model_src=$(model_for_face "$face")
    model_dir=$(resolve_model_dir "$model_src")
    bytes=$(find -L "$model_dir" -name '*.safetensors' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {print s+0}')
    mkdir -p "$OUT/$pid"
    : > "$OUT/$pid.log"
    if [ "$bytes" -eq 0 ]; then
        echo "R268-PROCESS-ABORT pid=$pid face=$face resolved_path=$model_dir weight_file_bytes=0" | tee -a "$OUT/$pid.log" "$SESSION_RAW"
        run_rc=1
        continue
    fi
    cat "$EXECUTED_BLOCK" > "$OUT/$pid.log"
    echo "R268-PROCESS-START pid=$pid face=$face gen_tokens=$gen resolved_path=$model_dir weight_file_bytes=$bytes" | tee -a "$OUT/$pid.log" "$SESSION_RAW"
    process_wheel=$(md5sum "$SHIPPING_SO" 2>/dev/null | awk '{print $1}')
    echo "R268-PROCESS-WHEEL ts=$(date -u +%H:%M:%S) pid=$pid face=$face path=$SHIPPING_SO wheel_md5=$process_wheel expected=$EXPECTED_SO" | tee -a "$OUT/$pid.log" "$SESSION_RAW"
    if [ "$process_wheel" != "$EXPECTED_SO" ]; then
        echo "R268-PROCESS-ABORT pid=$pid face=$face reason=wheel_mismatch" | tee -a "$OUT/$pid.log" "$SESSION_RAW"
        run_rc=1
        continue
    fi
    R264_RELEASE=0 R264_GEN_TOKENS="$gen" R264_PROCESS_ID="$pid" R264_ARM="$pid" R267_EXPECTED_SO_MD5="$EXPECTED_SO" \
        PYTHONPATH="$SHIPPING_PYROOT" RB_REPO="$REPO" RB_REPS=10 TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1 \
        timeout 60 "$PY" "$WRAPPER" "$face" "$model_dir" "$OUT/$pid" >> "$OUT/$pid.log" 2>&1
    face_rc=$?
    if [ -f "$OUT/$pid/$face.json" ]; then
        cp "$OUT/$pid/$face.json" "$OUT/$pid.json"
    fi
    echo "R268-PROCESS-DONE pid=$pid face=$face rc=$face_rc" | tee -a "$OUT/$pid.log" "$SESSION_RAW"
    grep -a '^B-RB' "$OUT/$pid.log" >> "$SESSION_RAW" || true
    post_process_wheel=$(md5sum "$SHIPPING_SO" 2>/dev/null | awk '{print $1}')
    echo "R268-PROCESS-POSTWHEEL ts=$(date -u +%H:%M:%S) pid=$pid face=$face path=$SHIPPING_SO wheel_md5=$post_process_wheel expected=$EXPECTED_SO" | tee -a "$OUT/$pid.log" "$SESSION_RAW"
    if [ "$post_process_wheel" != "$EXPECTED_SO" ]; then run_rc=1; fi
    if [ "$face_rc" -ne 0 ]; then run_rc=1; fi
done <<EOF
$SPECS
EOF
end_epoch=$(date +%s)
elapsed=$((end_epoch-start_epoch))
post_run_wheel=$(md5sum "$SHIPPING_SO" 2>/dev/null | awk '{print $1}')
echo "R268-POSTRUN-WHEEL ts=$(date -u +%H:%M:%S) path=$SHIPPING_SO wheel_md5=$post_run_wheel expected=$EXPECTED_SO" | tee -a "$SESSION_RAW"
if [ "$post_run_wheel" != "$EXPECTED_SO" ]; then run_rc=1; fi
echo "R268-DONE $(date -u +%H:%M:%S) active_card_elapsed_s=$elapsed run_rc=$run_rc" >> "$SESSION_RAW"
python3 "$R268_FINALIZE" "$OUT" "$run_rc" > "$OUT/finalize.log" 2>&1
finalize_rc=$?
if [ "$finalize_rc" -ne 0 ]; then run_rc=1; fi
cleanup
trap - EXIT
exit "$run_rc"
