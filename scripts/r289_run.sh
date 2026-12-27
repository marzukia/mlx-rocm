#!/bin/bash
# R279 answer-key board with reference yardsticks and an in-session paired arm.
set -uo pipefail
REPO=${REPO:?"REPO is required"}
OUT=${OUT:?"OUT is required"}
RECORD_HEAD=${RECORD_HEAD:?"RECORD_HEAD is required"}
BOX_NAME=${BOX_NAME:?"BOX_NAME is required"}
P13_PYROOT=${P13_PYROOT:?"P13_PYROOT is required"}
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
OBS_PROBE=${OBS_PROBE:-$SCRIPT_DIR/r289_observer.py}
WRAPPER=${WRAPPER:-$SCRIPT_DIR/r279_wrapper.py}
FROZEN_PROBE=${FROZEN_PROBE:-/var/tmp/r251-driver/scripts/r115_probe.py}
HOST_DEVICE_PROBE=${HOST_DEVICE_PROBE:-$SCRIPT_DIR/host_device_probe.py}
YARDSTICK=${YARDSTICK:-$SCRIPT_DIR/r279_yardstick.py}
VRAM_POLL=${VRAM_POLL:-$SCRIPT_DIR/r279_vram_poll.py}
FINALIZE=${FINALIZE:-$SCRIPT_DIR/r289_graded_finalize.py}
COST_PROBE=${COST_PROBE:-$SCRIPT_DIR/r289_cost_probe.py}
PACKAGE=${PACKAGE:-$SCRIPT_DIR/r289_package.py}
BRIEF=${BRIEF:-$SCRIPT_DIR/r289-pr-wheel.md}
PY=${PY:-$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/bin/python}
MODEL_SRC=${MODEL_SRC:-$HOME/models/Phi-4-mini-instruct-q8full}
SHIPPING_PYROOT=${SHIPPING_PYROOT:-/var/tmp/r289-pr-python}
GENERATE=${GENERATE:-$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx_lm/generate.py}
CACHE=${CACHE:-$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx_lm/models/cache.py}
SERVER=${SERVER:-$HOME/llama.cpp/build-rocm/bin/llama-server}
GGUF=${GGUF:-$HOME/.cache/huggingface/hub/models--unsloth--Phi-4-mini-instruct-GGUF/snapshots/78eb92a46fc37e6b524df991ed9aca9bc6aa7b80/Phi-4-mini-instruct.Q8_0.gguf}
LOCK_PATH=${LOCK_PATH:-/var/tmp/gpu.lock.1}
PORT=${PORT:-59997}
HARD_STOP=${HARD_STOP:-180}
EXPECTED_SO=637ff91e27b1ed966bec41335bd6e674
EXPECTED_FROZEN=827fc065c4d507d7549af16a45b98846
EXPECTED_SERVER=3c1f5c632b780f3ec521526ed8a96f6b
EXPECTED_GGUF=638ab78d9a60d636c768b0f0dbf9dcf7
EXPECTED_GENERATE=b6d0fc6763a7cabedff830e8ea7ab1e7
EXPECTED_CACHE=b42ec192015b9ec61f8645eed49922f7
SHIPPING_SO=$SHIPPING_PYROOT/mlx/lib/libmlx.so
PAIR_SPECS="r289_on_1:phi4-mini:1 r289_off_1:phi4-mini:0 r289_off_2:phi4-mini:0 r289_on_2:phi4-mini:1 r289_on_3:phi4-mini:1 r289_off_3:phi4-mini:0"
BOARD_FACES=""
LEGACY_FACES=""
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
    local source=$1 cache
    case "$source" in
        /*) printf '%s\n' "$source" ;;
        models/*) printf '%s\n' "$HOME/$source" ;;
        *) cache="$HOME/.cache/huggingface/hub/models--${source//\//--}"
            find "$cache/snapshots" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | head -1 ;;
    esac
}
weight_bytes() {
    find -L "$1" -name '*.safetensors' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {print s+0}'
}
if [ "${DRY:-0}" = "1" ]; then
    dry_rc=0
    printf 'R279-DRY repo=%s record_head=%s out=%s published_processes=10 computed_measured_processes=10 reference_phases=2 composition=cost_4+graded_6 hard_stop=%s\n' "$REPO" "$RECORD_HEAD" "$OUT" "$HARD_STOP"
    if ! PROVENANCE_PREFIX=R279 python3 "$HOST_DEVICE_PROBE"; then dry_rc=1; fi
    for path in "$SHIPPING_SO" "$OBS_PROBE" "$WRAPPER" "$FROZEN_PROBE" "$HOST_DEVICE_PROBE" "$YARDSTICK" "$VRAM_POLL" "$FINALIZE" "$COST_PROBE" "$PACKAGE" "$BRIEF" "$SERVER" "$GGUF" "$GENERATE" "$CACHE"; do
        if [ ! -f "$path" ]; then printf 'R279-DRY-ABORT missing=%s\n' "$path"; dry_rc=1; else printf 'R279-DRY-FILE path=%s md5=%s\n' "$path" "$(md5sum "$path" | awk '{print $1}')"; fi
    done
    for pair in "$EXPECTED_SO:$SHIPPING_SO" "$EXPECTED_FROZEN:$FROZEN_PROBE" "$EXPECTED_SERVER:$SERVER" "$EXPECTED_GGUF:$GGUF" "$EXPECTED_GENERATE:$GENERATE" "$EXPECTED_CACHE:$CACHE"; do
        expected=${pair%%:*}; path=${pair#*:}
        if [ "$(md5sum "$path" 2>/dev/null | awk '{print $1}')" != "$expected" ]; then printf 'R279-DRY-ABORT digest path=%s expected=%s\n' "$path" "$expected"; dry_rc=1; fi
    done
    for face in phi4-mini; do
        source=$(model_for_face "$face"); dir=$(resolve_model_dir "$source"); bytes=$(weight_bytes "$dir")
        printf 'R279-DRY-MODEL face=%s source=%s resolved=%s weight_bytes=%s\n' "$face" "$source" "$dir" "$bytes"
        if [ "$bytes" -eq 0 ] || [ "$bytes" -gt 12000000000 ]; then dry_rc=1; fi
    done
    printf 'R279-DRY-COST order=ON1,OFF1,OFF2,ON2 processes=4 reps=3\n'
    printf 'R279-DRY-PAIR order=ON1,OFF1,OFF2,ON2,ON3,OFF3 processes=6 reps=10 cold_excluded=1\n'
    printf 'R279-DRY-BOARD faces=%s processes_per_face=3 release=1\n' "$BOARD_FACES"
    printf 'R279-DRY-LEGACY faces=%s processes_per_face=3 release=0\n' "$LEGACY_FACES"
    printf 'R279-DRY-DONE rc=%s\n' "$dry_rc"
    exit "$dry_rc"
fi
if [ -e "$OUT" ]; then printf 'R279-ABORT OUT already exists: %s\n' "$OUT"; exit 1; fi
mkdir -p "$OUT"
SESSION=$OUT/session.log
ROOT_SESSION=$SESSION
: > "$SESSION"
GRADED_OUT=$OUT/graded
COST_OUT=$OUT/cost
mkdir -p "$GRADED_OUT" "$COST_OUT"
GRADED_SESSION=$GRADED_OUT/session.log
COST_SESSION=$COST_OUT/session.log
: > "$GRADED_SESSION"
: > "$COST_SESSION"
export BOX_NAME TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ROCR_VISIBLE_DEVICES=0
live_head=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || printf 'unknown')
printf 'R279-START iso=%s repo=%s live_head=%s record_head=%s out=%s published_processes=10 measured_processes=10 reference_phases=2 composition=cost_4+graded_6 hard_stop=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$REPO" "$live_head" "$RECORD_HEAD" "$OUT" "$HARD_STOP" | tee -a "$SESSION"
if ! PROVENANCE_PREFIX=R279 python3 "$HOST_DEVICE_PROBE" 2>&1 | tee -a "$SESSION"; then printf 'R279-ABORT host_device_probe\n' | tee -a "$SESSION"; exit 1; fi
for path in "$SHIPPING_SO" "$OBS_PROBE" "$WRAPPER" "$FROZEN_PROBE" "$HOST_DEVICE_PROBE" "$YARDSTICK" "$VRAM_POLL" "$FINALIZE" "$COST_PROBE" "$PACKAGE" "$BRIEF" "$SERVER" "$GGUF" "$GENERATE" "$CACHE"; do
    if [ ! -f "$path" ]; then printf 'R279-ABORT missing=%s\n' "$path" | tee -a "$SESSION"; exit 1; fi
    printf 'R279-FILE path=%s md5=%s\n' "$path" "$(md5sum "$path" | awk '{print $1}')" | tee -a "$SESSION"
done
for pair in "$EXPECTED_SO:$SHIPPING_SO" "$EXPECTED_FROZEN:$FROZEN_PROBE" "$EXPECTED_SERVER:$SERVER" "$EXPECTED_GGUF:$GGUF" "$EXPECTED_GENERATE:$GENERATE" "$EXPECTED_CACHE:$CACHE"; do
    expected=${pair%%:*}; path=${pair#*:}
    if [ "$(md5sum "$path" | awk '{print $1}')" != "$expected" ]; then printf 'R279-ABORT digest path=%s expected=%s\n' "$path" "$expected" | tee -a "$SESSION"; exit 1; fi
done
printf 'R279-CONFIG brief_md5=%s wheel_so_md5=%s frozen_probe_md5=%s server_md5=%s gguf_md5=%s lock=%s\n' "$(md5sum "$BRIEF" | awk '{print $1}')" "$EXPECTED_SO" "$EXPECTED_FROZEN" "$EXPECTED_SERVER" "$EXPECTED_GGUF" "$LOCK_PATH" | tee -a "$SESSION"
exec 9>"$LOCK_PATH"
if ! flock -n 9; then printf 'R279-ABORT lock held: %s\n' "$LOCK_PATH" | tee -a "$SESSION"; exit 1; fi
LOCKED=1
SRV_PID=
stop_server() {
    if [ -n "${SRV_PID:-}" ]; then kill "$SRV_PID" 2>/dev/null || true; wait "$SRV_PID" 2>/dev/null || true; SRV_PID=; fi
}
cleanup() {
    stop_server
    if [ "${LOCKED:-0}" = "1" ]; then flock -u 9; LOCKED=0; fi
}
trap cleanup EXIT
snapshot() { PROVENANCE_PREFIX=R279 python3 "$HOST_DEVICE_PROBE" --holder "phase=$1" 2>&1 | tee -a "$SESSION"; }
read_vram() {
    VRAM_TOTAL=$(cat /sys/class/drm/card0/device/mem_info_vram_total)
    VRAM_USED=$(cat /sys/class/drm/card0/device/mem_info_vram_used)
    VRAM_FREE=$((VRAM_TOTAL-VRAM_USED))
}
poll_settled() {
    POLL_MAX=50 POLL_INTERVAL=0.2 python3 "$VRAM_POLL" /sys/class/drm/card0/device/mem_info_vram_total /sys/class/drm/card0/device/mem_info_vram_used "$1" "$2" >> "$SESSION" 2>&1
}
run_yardstick() {
    phase=$1
    dir=$GRADED_OUT/yardstick_$phase
    mkdir -p "$dir"
    read_vram
    pre_stop_free=$VRAM_FREE
    "$SERVER" -m "$GGUF" -ngl 99 -t 8 --port "$PORT" -v > "$dir/server.log" 2>&1 &
    SRV_PID=$!
    ready=0
    server_i=0
    while [ "$server_i" -lt 60 ]; do
        if grep -q 'listening on' "$dir/server.log" 2>/dev/null; then ready=1; break; fi
        if ! kill -0 "$SRV_PID" 2>/dev/null; then break; fi
        sleep 1
        server_i=$((server_i+1))
    done
    if [ "$ready" -ne 1 ]; then
        printf 'R279-YARDSTICK-ABORT phase=%s reason=server_start\n' "$phase" | tee -a "$SESSION"
        stop_server
        return 1
    fi
    R279_REPO="$REPO" R279_SERVER="$SERVER" R279_GGUF="$GGUF" PYTHONPATH="$SHIPPING_PYROOT:$P13_PYROOT" timeout 180 "$PY" "$YARDSTICK" "$MODEL_SRC" "http://127.0.0.1:$PORT" "$phase" "$dir" > "$dir/client.log" 2>&1
    client_rc=$?
    cat "$dir/client.log" >> "$SESSION"
    read_vram
    pre_stop_free=$VRAM_FREE
    stop_server
    poll_settled "yardstick_${phase}_after_stop" "$pre_stop_free"; poll_rc=$?
    snapshot "yardstick_${phase}_after_teardown"
    if [ "$client_rc" -ne 0 ] || [ "$poll_rc" -ne 0 ]; then printf 'R279-YARDSTICK-ABORT phase=%s client_rc=%s poll_rc=%s\n' "$phase" "$client_rc" "$poll_rc" | tee -a "$SESSION"; return 1; fi
    return 0
}
run_process() {
    pid=$1; face=$2; release=$3
    if [ $(( $(date +%s)-start_epoch )) -ge "$HARD_STOP" ]; then printf 'R279-STOP pid=%s reason=hard_stop\n' "$pid" | tee -a "$SESSION"; stopped=1; run_rc=1; return 1; fi
    source=$(model_for_face "$face"); model_dir=$(resolve_model_dir "$source"); bytes=$(weight_bytes "$model_dir")
    if [ "$bytes" -eq 0 ] || [ "$bytes" -gt 12000000000 ]; then printf 'R279-PROCESS-ABORT pid=%s face=%s reason=model_budget bytes=%s\n' "$pid" "$face" "$bytes" | tee -a "$SESSION"; run_rc=1; return 1; fi
    process_dir=$GRADED_OUT/$pid
    mkdir -p "$process_dir"
    log=$process_dir/process.log
    : > "$log"
    printf 'R279-PROCESS-START pid=%s face=%s launcher_release=%s resolved_model=%s weight_bytes=%s reps=10 cold_excluded=1 timed_path=frozen_r115 generation_attached=1 max_tokens=1\n' "$pid" "$face" "$release" "$model_dir" "$bytes" | tee -a "$log" "$SESSION"
    printf 'R279-PROCESS-WHEEL pid=%s path=%s md5=%s\n' "$pid" "$SHIPPING_SO" "$(md5sum "$SHIPPING_SO" | awk '{print $1}')" | tee -a "$log" "$SESSION"
    export R269_PROCESS_ID="$pid" R279_OBS_PROBE="$OBS_PROBE" R279_FROZEN_PROBE="$FROZEN_PROBE"
    export R269_REPO="$REPO" R269_REPS=10 R269_EXPECTED_SO_MD5="$EXPECTED_SO" R269_ALLOW_FOREIGN_HOLDER=0
    export R279_EXPECTED_GENERATE="$EXPECTED_GENERATE" R279_EXPECTED_CACHE="$EXPECTED_CACHE"
    export R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$EXPECTED_SO" R70_REPS=10 R70_OUTPUT_GATE=1 R70_REQUIRE_RESIDENCY=0 R70_BINARY_SOURCE=R279_region_a_board
    export R115_TIMER_ARM=1 MLX_ROCM_PREFILL_CACHE_RELEASE="$release"
    printf 'R279-DRIVER pid=%s wrapper=%s observation_md5=%s frozen_md5=%s\n' "$pid" "$WRAPPER" "$(md5sum "$OBS_PROBE" | awk '{print $1}')" "$(md5sum "$FROZEN_PROBE" | awk '{print $1}')" | tee -a "$log" "$SESSION"
    PYTHONPATH="$SHIPPING_PYROOT:$P13_PYROOT" timeout 90 "$PY" "$WRAPPER" "$face" "$model_dir" "$process_dir" "$release" >> "$log" 2>&1
    face_rc=$?
    arm=OFF; if [ "$release" = "1" ]; then arm=ON; fi
    if [ -f "$process_dir/$face-$arm.json" ]; then cp "$process_dir/$face-$arm.json" "$GRADED_OUT/$pid.json"; fi
    printf 'R279-PROCESS-DONE pid=%s face=%s rc=%s\n' "$pid" "$face" "$face_rc" | tee -a "$log" "$SESSION"
    grep -aE '^R269-(REP|GEN8|FACE-DONE|ENV|HOLDER-CHECK)|^R279-INSTRUMENT' "$log" >> "$SESSION" || true
    post_wheel=$(md5sum "$SHIPPING_SO" | awk '{print $1}')
    if [ "$post_wheel" != "$EXPECTED_SO" ]; then run_rc=1; fi
    if [ "$face_rc" -ne 0 ]; then run_rc=1; return 1; fi
    return 0
}
run_cost_process() {
    pid=$1; release=$2
    if [ $(( $(date +%s)-start_epoch )) -ge "$HARD_STOP" ]; then printf 'R289-COST-STOP pid=%s reason=hard_stop\n' "$pid" | tee -a "$COST_SESSION"; stopped=1; run_rc=1; return 1; fi
    model_dir=$(resolve_model_dir "$MODEL_SRC"); bytes=$(weight_bytes "$model_dir")
    if [ "$bytes" -eq 0 ] || [ "$bytes" -gt 12000000000 ]; then printf 'R289-COST-ABORT pid=%s reason=model_budget bytes=%s\n' "$pid" "$bytes" | tee -a "$COST_SESSION"; run_rc=1; return 1; fi
    process_dir=$COST_OUT/$pid
    mkdir -p "$process_dir"
    log=$process_dir/process.log
    : > "$log"
    printf 'R289-COST-PROCESS-START pid=%s face=phi4-mini launcher_release=%s resolved_model=%s weight_bytes=%s reps=3 instrument=cost_probe_not_graded_ruler wheel_md5=%s\n' "$pid" "$release" "$model_dir" "$bytes" "$(md5sum "$SHIPPING_SO" | awk '{print $1}')" | tee -a "$log" "$COST_SESSION"
    export R289_PROCESS_ID="$pid"
    export R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$EXPECTED_SO" R70_REPS=3 R70_OUTPUT_GATE=0 R70_REQUIRE_RESIDENCY=0 R70_BINARY_SOURCE=R289_cost_probe
    export R115_TIMER_ARM=1 MLX_ROCM_PREFILL_CACHE_RELEASE="$release"
    PYTHONPATH="$SHIPPING_PYROOT:$P13_PYROOT" timeout 90 "$PY" "$COST_PROBE" phi4-mini "$model_dir" "$process_dir" unprofiled >> "$log" 2>&1
    face_rc=$?
    if [ -f "$process_dir/phi4-mini-unprofiled.json" ]; then cp "$process_dir/phi4-mini-unprofiled.json" "$COST_OUT/$pid.json"; fi
    printf 'R289-COST-PROCESS-DONE pid=%s face=phi4-mini rc=%s\n' "$pid" "$face_rc" | tee -a "$log" "$COST_SESSION"
    grep -aE '^R289-COST-RELEASE|^R70-(REP|ENV|ARM-DONE|ERROR)' "$log" >> "$COST_SESSION" || true
    if [ "$face_rc" -ne 0 ]; then run_rc=1; return 1; fi
    return 0
}
run_rc=0
stopped=0
start_epoch=$(date +%s)
root_start_epoch=$start_epoch
snapshot before
for spec in r289_cost_on_1:1 r289_cost_off_1:0 r289_cost_off_2:0 r289_cost_on_2:1; do
    pid=${spec%%:*}; release=${spec##*:}
    run_cost_process "$pid" "$release" || true
    if [ "$stopped" -eq 1 ]; then break; fi
done
SESSION=$GRADED_SESSION
printf 'R279-START iso=%s repo=%s live_head=%s record_head=%s out=%s published_processes=6 measured_processes=6 reference_phases=2 composition=graded_abba_6 hard_stop=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$REPO" "$live_head" "$RECORD_HEAD" "$OUT" "$HARD_STOP" | tee -a "$SESSION"
if ! PROVENANCE_PREFIX=R279 python3 "$HOST_DEVICE_PROBE" 2>&1 | tee -a "$SESSION"; then printf 'R279-ABORT graded_host_device_probe\n' | tee -a "$SESSION"; exit 1; fi
start_epoch=$(date +%s)
snapshot graded_before
if ! run_yardstick start; then run_rc=1; stopped=1; fi
if [ "$stopped" -eq 0 ]; then
    for spec in $PAIR_SPECS; do
        pid=${spec%%:*}; rest=${spec#*:}; face=${rest%%:*}; release=${rest##*:}
        run_process "$pid" "$face" "$release" || true
        if [ "$stopped" -eq 1 ]; then break; fi
    done
fi
if [ "$stopped" -eq 0 ]; then
    snapshot before_board
    for face in $BOARD_FACES; do
        for slot in 1 2 3; do
            run_process "board_${face}_${slot}" "$face" 1 || true
            if [ "$stopped" -eq 1 ]; then break 2; fi
        done
    done
fi
if [ "$stopped" -eq 0 ]; then
    for face in $LEGACY_FACES; do
        for slot in 1 2 3; do
            run_process "legacy_${face}_${slot}" "$face" 0 || true
            if [ "$stopped" -eq 1 ]; then break 2; fi
        done
    done
fi
if [ "$stopped" -eq 0 ]; then
    snapshot after_measured
    if ! run_yardstick end; then run_rc=1; fi
fi
snapshot after_teardown
post_wheel=$(md5sum "$SHIPPING_SO" | awk '{print $1}')
if [ "$post_wheel" != "$EXPECTED_SO" ]; then run_rc=1; fi
printf 'R279-POSTWHEEL path=%s md5=%s\n' "$SHIPPING_SO" "$post_wheel" | tee -a "$SESSION"
printf 'R279-DONE iso=%s active_card_elapsed_s=%s run_rc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(( $(date +%s)-start_epoch ))" "$run_rc" | tee -a "$SESSION"
python3 "$FINALIZE" "$GRADED_OUT" "$run_rc" > "$GRADED_OUT/finalize.log" 2>&1
finalize_rc=$?
if [ "$finalize_rc" -ne 0 ]; then run_rc=1; fi
cat "$GRADED_SESSION" >> "$ROOT_SESSION"
printf 'R289-DONE iso=%s active_card_elapsed_s=%s run_rc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(( $(date +%s)-root_start_epoch ))" "$run_rc" | tee -a "$ROOT_SESSION"
python3 "$PACKAGE" "$OUT" "$run_rc" > "$OUT/package.log" 2>&1
package_rc=$?
if [ "$package_rc" -ne 0 ]; then run_rc=1; fi
cleanup
trap - EXIT
exit "$run_rc"
