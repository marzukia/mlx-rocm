#!/bin/bash
# R297 two-wheel answer attribution with reference yardsticks.
set -uo pipefail
REPO=${REPO:?"REPO is required"}
OUT=${OUT:?"OUT is required"}
RECORD_HEAD=${RECORD_HEAD:?"RECORD_HEAD is required"}
PR_HEAD=${PR_HEAD:-ec9afe467ae670fef79f32ec77b04b861336b49a}
BOX_NAME=${BOX_NAME:?"BOX_NAME is required"}
P13_PYROOT=${P13_PYROOT:?"P13_PYROOT is required"}
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
OBS_PROBE=${OBS_PROBE:-$SCRIPT_DIR/r297_observer.py}
WRAPPER=${WRAPPER:-$SCRIPT_DIR/r279_wrapper.py}
FROZEN_PROBE=${FROZEN_PROBE:-/var/tmp/r251-driver/scripts/r115_probe.py}
HOST_DEVICE_PROBE=${HOST_DEVICE_PROBE:-$SCRIPT_DIR/host_device_probe.py}
YARDSTICK=${YARDSTICK:-$SCRIPT_DIR/r279_yardstick.py}
VRAM_POLL=${VRAM_POLL:-$SCRIPT_DIR/r279_vram_poll.py}
FINALIZE=${FINALIZE:-$SCRIPT_DIR/r297_finalize.py}
BRIEF=${BRIEF:-$SCRIPT_DIR/../evidence/p13-1218/briefs/r297-pr-head-move.md}
PY=${PY:-$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/bin/python}
PR_MODEL_SRC=${PR_MODEL_SRC:-$HOME/models/Phi-4-mini-instruct-q8full}
Q_MODEL_SRC=${Q_MODEL_SRC:-$HOME/models/Qwen3.5-4B-4bit}
PR_PYROOT=${PR_PYROOT:-/var/tmp/r294-lane/python}
CAND_PYROOT=${CAND_PYROOT:-$PR_PYROOT}
DEP_PYROOT=${DEP_PYROOT:-/var/tmp/r294-python}
GENERATE=${GENERATE:-$DEP_PYROOT/mlx_lm/generate.py}
CACHE=${CACHE:-$DEP_PYROOT/mlx_lm/models/cache.py}
SERVER=${SERVER:-$HOME/llama.cpp/build-rocm/bin/llama-server}
GGUF=${GGUF:-$HOME/.cache/huggingface/hub/models--unsloth--Phi-4-mini-instruct-GGUF/snapshots/78eb92a46fc37e6b524df991ed9aca9bc6aa7b80/Phi-4-mini-instruct.Q8_0.gguf}
LOCK_PATH=${LOCK_PATH:-/var/tmp/gpu.lock.1}
PORT=${PORT:-59997}
PROCESS_HARD_STOP=${PROCESS_HARD_STOP:-90}
SESSION_HARD_STOP=${SESSION_HARD_STOP:-600}
PR_SO=${PR_SO:-d69f4b2b0309397d38f26a4fcab4aa26}
CAND_SO=$PR_SO
EXPECTED_FROZEN=827fc065c4d507d7549af16a45b98846
EXPECTED_SERVER=3c1f5c632b780f3ec521526ed8a96f6b
EXPECTED_GGUF=638ab78d9a60d636c768b0f0dbf9dcf7
EXPECTED_GENERATE=${EXPECTED_GENERATE:-4ad7ae0aa223e98f799cccc0f0149a0f}
EXPECTED_CACHE=b42ec192015b9ec61f8645eed49922f7
PROCESS_SPECS=${PROCESS_SPECS:-"r297_gemma_1:gemma-4-e4b:pr:0:1 r297_llama31_1:llama31-8b:pr:0:2 r297_llama32_1:llama32-3b:pr:0:3 r297_mistral_1:mistral-7b:pr:0:4 r297_nemotron_1:nemotron-e4b:pr:0:5 r297_qwen35_1:qwen35-4b:pr:0:6"}
export R297_SPECS="${R297_SPECS:-$PROCESS_SPECS}"
PROCESS_RELEASE=$(printf '%s\n' "$PROCESS_SPECS" | awk -F: 'NR == 1 {print $4}')
model_for_face() {
    case "$1" in
        phi4-mini) printf '%s\n' "$PR_MODEL_SRC" ;;
        gemma-4-e4b) printf '%s\n' "$HOME/models/gemma-4-e4b-it-4bit" ;;
        llama31-8b) printf '%s\n' 'mlx-community/Llama-3.1-8B-Instruct-4bit' ;;
        llama32-3b) printf '%s\n' 'mlx-community/Llama-3.2-3B-Instruct-4bit' ;;
        mistral-7b) printf '%s\n' 'mlx-community/Mistral-7B-Instruct-v0.3-4bit' ;;
        nemotron-e4b) printf '%s\n' "$HOME/models/Nemotron-3.5-Bolt-E4B-4bit" ;;
        qwen35-4b) printf '%s\n' "$Q_MODEL_SRC" ;;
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
    printf 'R297-DRY repo=%s record_head=%s out=%s processes=6 composition=six_faces_off release_knob=%s process_hard_stop=%s session_hard_stop=%s\n' "$REPO" "$RECORD_HEAD" "$OUT" "$PROCESS_RELEASE" "$PROCESS_HARD_STOP" "$SESSION_HARD_STOP"
    for path in "$PR_PYROOT/mlx/lib/libmlx.so" "$CAND_PYROOT/mlx/lib/libmlx.so" "$OBS_PROBE" "$WRAPPER" "$FROZEN_PROBE" "$HOST_DEVICE_PROBE" "$YARDSTICK" "$VRAM_POLL" "$FINALIZE" "$BRIEF" "$SERVER" "$GGUF" "$GENERATE" "$CACHE"; do
        if [ ! -f "$path" ]; then printf 'R297-DRY-ABORT missing=%s\n' "$path"; dry_rc=1; else printf 'R297-DRY-FILE path=%s md5=%s\n' "$path" "$(md5sum "$path" | awk '{print $1}')"; fi
    done
    for pair in "$PR_SO:$PR_PYROOT/mlx/lib/libmlx.so" "$CAND_SO:$CAND_PYROOT/mlx/lib/libmlx.so" "$EXPECTED_FROZEN:$FROZEN_PROBE" "$EXPECTED_SERVER:$SERVER" "$EXPECTED_GGUF:$GGUF" "$EXPECTED_GENERATE:$GENERATE" "$EXPECTED_CACHE:$CACHE"; do
        expected=${pair%%:*}; path=${pair#*:}
        if [ "$(md5sum "$path" 2>/dev/null | awk '{print $1}')" != "$expected" ]; then printf 'R297-DRY-ABORT digest path=%s expected=%s\n' "$path" "$expected"; dry_rc=1; fi
    done
    for face in gemma-4-e4b llama31-8b llama32-3b mistral-7b nemotron-e4b qwen35-4b; do
        source=$(model_for_face "$face"); dir=$(resolve_model_dir "$source"); bytes=$(weight_bytes "$dir")
        printf 'R297-DRY-MODEL face=%s source=%s resolved=%s weight_bytes=%s\n' "$face" "$source" "$dir" "$bytes"
        if [ "$bytes" -eq 0 ] || [ "$bytes" -gt 12000000000 ]; then dry_rc=1; fi
    done
    printf 'R297-DRY-ORDER %s\n' "$PROCESS_SPECS"
    printf 'R297-DRY-DONE rc=%s\n' "$dry_rc"
    exit "$dry_rc"
fi
start_epoch=$(date +%s)
elapsed_written=0
SESSION=
SRV_PID=
LOCKED=0
stop_server() {
    if [ -n "${SRV_PID:-}" ]; then kill "$SRV_PID" 2>/dev/null || true; wait "$SRV_PID" 2>/dev/null || true; SRV_PID=; fi
}
cleanup() {
    stop_server
    if [ "${LOCKED:-0}" = "1" ]; then flock -u 9; LOCKED=0; fi
}
write_elapsed() {
    if [ "${elapsed_written:-0}" = "1" ]; then return 0; fi
    elapsed_written=1
    if [ -n "${SESSION:-}" ]; then
        printf 'R297-DONE iso=%s active_card_elapsed_s=%s run_rc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(( $(date +%s)-start_epoch ))" "${run_rc:-1}" | tee -a "$SESSION"
    else
        printf 'R297-DONE iso=%s active_card_elapsed_s=%s run_rc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(( $(date +%s)-start_epoch ))" "${run_rc:-1}"
    fi
}
trap 'write_elapsed; cleanup' EXIT
if [ -e "$OUT" ]; then printf 'R297-ABORT OUT already exists: %s\n' "$OUT"; exit 1; fi
mkdir -p "$OUT"
SESSION=$OUT/session.log
: > "$SESSION"
export BOX_NAME TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ROCR_VISIBLE_DEVICES=0
live_head=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || printf 'unknown')
printf 'R297-START iso=%s repo=%s live_head=%s record_head=%s out=%s processes=6 composition=six_faces_off release_knob=%s process_count_basis=detailed_line_14 process_hard_stop=%s session_hard_stop=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$REPO" "$live_head" "$RECORD_HEAD" "$OUT" "$PROCESS_RELEASE" "$PROCESS_HARD_STOP" "$SESSION_HARD_STOP" | tee -a "$SESSION"
if ! PROVENANCE_PREFIX=R297 python3 "$HOST_DEVICE_PROBE" 2>&1 | tee -a "$SESSION"; then printf 'R297-ABORT host_device_probe\n' | tee -a "$SESSION"; exit 1; fi
for path in "$PR_PYROOT/mlx/lib/libmlx.so" "$CAND_PYROOT/mlx/lib/libmlx.so" "$OBS_PROBE" "$WRAPPER" "$FROZEN_PROBE" "$HOST_DEVICE_PROBE" "$YARDSTICK" "$VRAM_POLL" "$FINALIZE" "$BRIEF" "$SERVER" "$GGUF" "$GENERATE" "$CACHE"; do
    if [ ! -f "$path" ]; then printf 'R297-ABORT missing=%s\n' "$path" | tee -a "$SESSION"; exit 1; fi
    printf 'R297-FILE path=%s md5=%s\n' "$path" "$(md5sum "$path" | awk '{print $1}')" | tee -a "$SESSION"
done
for pair in "$PR_SO:$PR_PYROOT/mlx/lib/libmlx.so" "$CAND_SO:$CAND_PYROOT/mlx/lib/libmlx.so" "$EXPECTED_FROZEN:$FROZEN_PROBE" "$EXPECTED_SERVER:$SERVER" "$EXPECTED_GGUF:$GGUF" "$EXPECTED_GENERATE:$GENERATE" "$EXPECTED_CACHE:$CACHE"; do
    expected=${pair%%:*}; path=${pair#*:}
    if [ "$(md5sum "$path" | awk '{print $1}')" != "$expected" ]; then printf 'R297-ABORT digest path=%s expected=%s\n' "$path" "$expected" | tee -a "$SESSION"; exit 1; fi
done
printf 'R297-CONFIG brief_md5=%s pr_head=%s pr_wheel=%s candidate_wheel=%s frozen_probe_md5=%s server_md5=%s gguf_md5=%s lock=%s\n' "$(md5sum "$BRIEF" | awk '{print $1}')" "$PR_HEAD" "$PR_SO" "$CAND_SO" "$EXPECTED_FROZEN" "$EXPECTED_SERVER" "$EXPECTED_GGUF" "$LOCK_PATH" | tee -a "$SESSION"
exec 9>"$LOCK_PATH"
if ! flock -n 9; then printf 'R297-ABORT lock held: %s\n' "$LOCK_PATH" | tee -a "$SESSION"; exit 1; fi
LOCKED=1
snapshot() { PROVENANCE_PREFIX=R297 python3 "$HOST_DEVICE_PROBE" --holder "phase=$1" 2>&1 | tee -a "$SESSION"; }
read_vram() {
    VRAM_TOTAL=$(cat /sys/class/drm/card0/device/mem_info_vram_total)
    VRAM_USED=$(cat /sys/class/drm/card0/device/mem_info_vram_used)
    VRAM_FREE=$((VRAM_TOTAL-VRAM_USED))
}
poll_settled() {
    POLL_MAX=50 POLL_INTERVAL=0.2 python3 "$VRAM_POLL" /sys/class/drm/card0/device/mem_info_vram_total /sys/class/drm/card0/device/mem_info_vram_used "$1" "$2" >> "$SESSION" 2>&1
}
stop_server() {
    if [ -n "${SRV_PID:-}" ]; then kill "$SRV_PID" 2>/dev/null || true; wait "$SRV_PID" 2>/dev/null || true; SRV_PID=; fi
}
run_yardstick() {
    phase=$1
    if [ $(( $(date +%s)-start_epoch )) -ge "$SESSION_HARD_STOP" ]; then printf 'R297-SESSION-STOP phase=%s reason=session_hard_stop\n' "$phase" | tee -a "$SESSION"; stopped=1; run_rc=1; return 1; fi
    dir=$OUT/yardstick_$phase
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
        printf 'R297-YARDSTICK-ABORT phase=%s reason=server_start\n' "$phase" | tee -a "$SESSION"
        stop_server
        return 1
    fi
    R279_REPO="$REPO" R279_SERVER="$SERVER" R279_GGUF="$GGUF" PYTHONPATH="$PR_PYROOT:$DEP_PYROOT:$P13_PYROOT" timeout 180 "$PY" "$YARDSTICK" "$PR_MODEL_SRC" "http://127.0.0.1:$PORT" "$phase" "$dir" > "$dir/client.log" 2>&1
    client_rc=$?
    cat "$dir/client.log" >> "$SESSION"
    read_vram
    pre_stop_free=$VRAM_FREE
    stop_server
    poll_settled "yardstick_${phase}_after_stop" "$pre_stop_free"; poll_rc=$?
    snapshot "yardstick_${phase}_after_teardown"
    if [ "$client_rc" -ne 0 ] || [ "$poll_rc" -ne 0 ]; then printf 'R297-YARDSTICK-ABORT phase=%s client_rc=%s poll_rc=%s\n' "$phase" "$client_rc" "$poll_rc" | tee -a "$SESSION"; return 1; fi
    return 0
}
run_process() {
    local pid=$1 face=$2 wheel=$3 release=$4 position=$5
    local wheel_root expected source model_dir bytes process_dir log arm post_wheel
    if [ $(( $(date +%s)-start_epoch )) -ge "$SESSION_HARD_STOP" ]; then printf 'R297-SESSION-STOP pid=%s reason=session_hard_stop\n' "$pid" | tee -a "$SESSION"; stopped=1; run_rc=1; return 1; fi
    if [ "$wheel" = "pr" ]; then wheel_root=$PR_PYROOT; expected=$PR_SO; else wheel_root=$CAND_PYROOT; expected=$CAND_SO; fi
    source=$(model_for_face "$face"); model_dir=$(resolve_model_dir "$source"); bytes=$(weight_bytes "$model_dir")
    if [ "$bytes" -eq 0 ] || [ "$bytes" -gt 12000000000 ]; then printf 'R297-PROCESS-ABORT pid=%s face=%s reason=model_budget bytes=%s\n' "$pid" "$face" "$bytes" | tee -a "$SESSION"; run_rc=1; return 1; fi
    process_dir=$OUT/$pid
    mkdir -p "$process_dir"
    log=$process_dir/process.log
    : > "$log"
    arm=OFF; if [ "$release" = "1" ]; then arm=ON; fi
    printf 'R297-PROCESS-START pid=%s face=%s wheel=%s wheel_md5=%s position=%s release_knob=%s resolved_release=%s live_head=%s resolved_model=%s weight_bytes=%s reps=10 cold_excluded=1 timed_path=frozen_r115 generation_attached=1 max_tokens=1 active_card_elapsed_s=%s\n' "$pid" "$face" "$wheel" "$expected" "$position" "$release" "$arm" "$live_head" "$model_dir" "$bytes" "$(( $(date +%s)-start_epoch ))" | tee -a "$log" "$SESSION"
    export R269_PROCESS_ID="$pid" R279_OBS_PROBE="$OBS_PROBE" R279_FROZEN_PROBE="$FROZEN_PROBE"
    export R269_REPO="$REPO" R269_REPS=10 R269_EXPECTED_SO_MD5="$expected" R269_ALLOW_FOREIGN_HOLDER=0
    export R279_EXPECTED_GENERATE="$EXPECTED_GENERATE" R279_EXPECTED_CACHE="$EXPECTED_CACHE"
    export R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$expected" R70_REPS=10 R70_OUTPUT_GATE=1 R70_REQUIRE_RESIDENCY=0 R70_BINARY_SOURCE=R297_attribution
    export R115_TIMER_ARM=1 MLX_ROCM_PREFILL_CACHE_RELEASE="$release"
    printf 'R297-DRIVER pid=%s wrapper=%s observation_md5=%s frozen_md5=%s pythonpath=%s\n' "$pid" "$WRAPPER" "$(md5sum "$OBS_PROBE" | awk '{print $1}')" "$(md5sum "$FROZEN_PROBE" | awk '{print $1}')" "$wheel_root:$DEP_PYROOT:$P13_PYROOT" | tee -a "$log" "$SESSION"
    PYTHONPATH="$wheel_root:$DEP_PYROOT:$P13_PYROOT" timeout "$PROCESS_HARD_STOP" "$PY" "$WRAPPER" "$face" "$model_dir" "$process_dir" "$release" >> "$log" 2>&1
    face_rc=$?
    if [ -f "$process_dir/$face-$arm.json" ]; then cp "$process_dir/$face-$arm.json" "$OUT/$pid.json"; fi
    deaths=$(grep -ac '"error"' "$log" || true)
    printf 'R297-PROCESS-DONE pid=%s face=%s wheel=%s rc=%s deaths=%s active_card_elapsed_s=%s\n' "$pid" "$face" "$wheel" "$face_rc" "$deaths" "$(( $(date +%s)-start_epoch ))" | tee -a "$log" "$SESSION"
    grep -aE '^R269-(REP|GEN8|FACE-DONE|ENV|HOLDER-CHECK)|^R279-INSTRUMENT' "$log" >> "$SESSION" || true
    post_wheel=$(md5sum "$wheel_root/mlx/lib/libmlx.so" | awk '{print $1}')
    if [ "$post_wheel" != "$expected" ]; then run_rc=1; fi
    if [ "$face_rc" -ne 0 ]; then run_rc=1; return 1; fi
    return 0
}
run_rc=0
stopped=0
snapshot before
if ! run_yardstick start; then run_rc=1; stopped=1; fi
if [ "$stopped" -eq 0 ]; then
    for spec in $PROCESS_SPECS; do
        IFS=: read -r pid face wheel release position <<< "$spec"
        run_process "$pid" "$face" "$wheel" "$release" "$position" || true
        if [ "$stopped" -eq 1 ]; then break; fi
    done
fi
if [ "$stopped" -eq 0 ]; then
    snapshot after_measured
    if ! run_yardstick end; then run_rc=1; fi
fi
snapshot after_teardown
for pair in "$PR_SO:$PR_PYROOT/mlx/lib/libmlx.so" "$CAND_SO:$CAND_PYROOT/mlx/lib/libmlx.so"; do
    expected=${pair%%:*}; path=${pair#*:}; post_wheel=$(md5sum "$path" | awk '{print $1}')
    printf 'R297-POSTWHEEL path=%s md5=%s\n' "$path" "$post_wheel" | tee -a "$SESSION"
    if [ "$post_wheel" != "$expected" ]; then run_rc=1; fi
done
write_elapsed
mkdir -p "$OUT/driver"
cp "$SCRIPT_DIR/r297_run.sh" "$SCRIPT_DIR/r297_observer.py" "$SCRIPT_DIR/r297_finalize.py" "$SCRIPT_DIR/bank_scrub.py" "$SCRIPT_DIR/r279_wrapper.py" "$SCRIPT_DIR/r279_yardstick.py" "$OUT/driver/"
mkdir -p "$OUT/build"
cp /var/tmp/r294-build-session.env /var/tmp/r294-build.log /var/tmp/r294-build-console.log /var/tmp/r294-symbol-scan.txt /var/tmp/r294_remote_build.sh "$OUT/build/"
python3 "$FINALIZE" "$OUT" "$run_rc" > "$OUT/finalize.log" 2>&1
finalize_rc=$?
if [ "$finalize_rc" -ne 0 ]; then run_rc=1; fi
cleanup
trap - EXIT
exit "$run_rc"
