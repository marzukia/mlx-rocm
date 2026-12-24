#!/bin/bash
# R296 leg 2: one locked reference-engine generation on the fixed Qwen35 prompt.
set -uo pipefail
REPO=${REPO:?"REPO is required"}
OUT=${OUT:?"OUT is required"}
RECORD_HEAD=${RECORD_HEAD:?"RECORD_HEAD is required"}
BOX_NAME=${BOX_NAME:?"BOX_NAME is required"}
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
MODEL_SRC=${MODEL_SRC:-$HOME/models/Qwen3.5-4B-4bit}
MODEL_FILE=${MODEL_FILE:-$HOME/.cache/huggingface/hub/models--unsloth--Qwen3.5-4B-GGUF/snapshots/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q4_K_M.gguf}
SOURCE_MODEL_FILE=${SOURCE_MODEL_FILE:-$MODEL_SRC/model.safetensors}
SERVER=${SERVER:-$HOME/llama.cpp/build-rocm/bin/llama-server}
LLAMA_REPO=${LLAMA_REPO:-$HOME/llama.cpp}
PY=${PY:-$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/bin/python}
HOST_DEVICE_PROBE=${HOST_DEVICE_PROBE:-$SCRIPT_DIR/host_device_probe.py}
PORT=${PORT:-59998}
HARD_STOP=${HARD_STOP:-150}
LOCK_PATH=${LOCK_PATH:-/var/tmp/gpu.lock.1}
P13_PYROOT=${P13_PYROOT:-$REPO}
PR_PYROOT=${PR_PYROOT:-/var/tmp/r294-lane/python}
DEP_PYROOT=${DEP_PYROOT:-/var/tmp/r294-python}
export PYTHONPATH="$PR_PYROOT:$DEP_PYROOT:$P13_PYROOT"
if [ "${DRY:-0}" = "1" ]; then
    dry_rc=0
    for path in "$MODEL_FILE" "$SOURCE_MODEL_FILE" "$SERVER" "$HOST_DEVICE_PROBE" "$SCRIPT_DIR/r296_client.py" "$SCRIPT_DIR/r296_finalize.py" "$SCRIPT_DIR/bank_scrub.py"; do
        if [ ! -f "$path" ]; then printf 'R296-DRY-ABORT missing=%s\n' "$path"; dry_rc=1; else printf 'R296-DRY-FILE path=%s md5=%s\n' "$path" "$(md5sum "$path" | awk '{print $1}')"; fi
    done
    if [ "$dry_rc" -eq 0 ]; then
        R296_REPO="$REPO" R296_MODEL_FILE="$MODEL_FILE" R296_SOURCE_MODEL_FILE="$SOURCE_MODEL_FILE" R296_SERVER="$SERVER" R296_LLAMA_REPO="$LLAMA_REPO" R296_DRY=1 \
            "$PY" "$SCRIPT_DIR/r296_client.py" "$MODEL_SRC" "http://127.0.0.1:$PORT" "$OUT/dry" || dry_rc=$?
    fi
    printf 'R296-DRY-DONE rc=%s hard_stop=%s\n' "$dry_rc" "$HARD_STOP"
    exit "$dry_rc"
fi
start_epoch=$(date +%s)
elapsed_written=0
SESSION=
SRV_PID=
LOCKED=0
run_rc=1
stop_server() {
    if [ -n "${SRV_PID:-}" ]; then kill "$SRV_PID" 2>/dev/null || true; wait "$SRV_PID" 2>/dev/null || true; SRV_PID=; fi
}
write_elapsed() {
    if [ "${elapsed_written:-0}" = "1" ]; then return 0; fi
    elapsed_written=1
    if [ -n "${SESSION:-}" ]; then
        printf 'R296-DONE iso=%s active_card_elapsed_s=%s run_rc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(( $(date +%s)-start_epoch ))" "$run_rc" | tee -a "$SESSION"
    else
        printf 'R296-DONE iso=%s active_card_elapsed_s=%s run_rc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(( $(date +%s)-start_epoch ))" "$run_rc"
    fi
}
cleanup() {
    stop_server
    if [ "${LOCKED:-0}" = "1" ]; then flock -u 9; LOCKED=0; fi
}
trap 'write_elapsed; cleanup' EXIT
if [ -e "$OUT" ]; then printf 'R296-ABORT OUT already exists: %s\n' "$OUT"; exit 1; fi
mkdir -p "$OUT"
SESSION=$OUT/session.log
: > "$SESSION"
export BOX_NAME TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ROCR_VISIBLE_DEVICES=0
live_head=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || printf 'unknown')
printf 'R296-START iso=%s repo=%s live_head=%s record_head=%s out=%s model_src=%s model_file=%s source_model_file=%s server=%s hard_stop=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$REPO" "$live_head" "$RECORD_HEAD" "$OUT" "$MODEL_SRC" "$MODEL_FILE" "$SOURCE_MODEL_FILE" "$SERVER" "$HARD_STOP" | tee -a "$SESSION"
if ! PROVENANCE_PREFIX=R296 python3 "$HOST_DEVICE_PROBE" 2>&1 | tee -a "$SESSION"; then printf 'R296-ABORT host_device_probe\n' | tee -a "$SESSION"; exit 1; fi
for path in "$MODEL_FILE" "$SOURCE_MODEL_FILE" "$SERVER" "$HOST_DEVICE_PROBE" "$SCRIPT_DIR/r296_client.py" "$SCRIPT_DIR/r296_finalize.py" "$SCRIPT_DIR/bank_scrub.py"; do
    if [ ! -f "$path" ]; then printf 'R296-ABORT missing=%s\n' "$path" | tee -a "$SESSION"; exit 1; fi
    printf 'R296-FILE path=%s md5=%s\n' "$path" "$(md5sum "$path" | awk '{print $1}')" | tee -a "$SESSION"
done
exec 9>"$LOCK_PATH"
if ! flock -n 9; then printf 'R296-ABORT lock held: %s\n' "$LOCK_PATH" | tee -a "$SESSION"; exit 1; fi
LOCKED=1
"$SERVER" -m "$MODEL_FILE" -ngl 99 -t 8 --port "$PORT" -v > "$OUT/server.log" 2>&1 &
SRV_PID=$!
ready=0
for server_i in $(seq 1 60); do
    if grep -q 'listening on' "$OUT/server.log" 2>/dev/null; then ready=1; break; fi
    if ! kill -0 "$SRV_PID" 2>/dev/null; then break; fi
    sleep 1
done
if [ "$ready" -ne 1 ]; then printf 'R296-ABORT server_start\n' | tee -a "$SESSION"; exit 1; fi
R296_REPO="$REPO" R296_MODEL_FILE="$MODEL_FILE" R296_SOURCE_MODEL_FILE="$SOURCE_MODEL_FILE" R296_SERVER="$SERVER" R296_LLAMA_REPO="$LLAMA_REPO" \
    timeout 120 "$PY" "$SCRIPT_DIR/r296_client.py" "$MODEL_SRC" "http://127.0.0.1:$PORT" "$OUT" > "$OUT/client.log" 2>&1
client_rc=$?
cat "$OUT/client.log" >> "$SESSION"
stop_server
run_rc=$client_rc
write_elapsed
mkdir -p "$OUT/driver"
cp "$SCRIPT_DIR/r296_client.py" "$SCRIPT_DIR/r296_finalize.py" "$SCRIPT_DIR/bank_scrub.py" "$OUT/driver/"
python3 "$SCRIPT_DIR/r296_finalize.py" "$OUT" "$run_rc" > "$OUT/finalize.log" 2>&1
finalize_rc=$?
if [ "$finalize_rc" -ne 0 ]; then run_rc=1; fi
cleanup
trap - EXIT
exit "$run_rc"
