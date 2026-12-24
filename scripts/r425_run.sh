#!/bin/bash
set -u
OUT=/var/tmp/r425-output
LOCK=/var/tmp/gpu.lock.1
PY=/home/andryo/.venvs/mlx-rocm-p13/bin/python
REPO=/var/tmp/r309-lane
DEP=/var/tmp/r309-python
SCRIPT_DIR=/var/tmp/r425-scripts
MODEL_SRC=/home/andryo/models/Qwen3.5-4B-4bit
PHI_MODEL=/home/andryo/models/Phi-4-mini-instruct-q8full
MODEL_FILE=/home/andryo/models/Qwen3.5-4B-Q4_K_M.gguf
SOURCE_MODEL=/home/andryo/models/Qwen3.5-4B-4bit/model.safetensors
SERVER=/home/andryo/llama.cpp/build-rocm/bin/llama-server
LLAMA_REPO=/home/andryo/llama.cpp
BOARD=/var/tmp/r309-board-attempt2/qwen35-4b.json
SHIPPED=/var/tmp/r422-output/shipped-control/phi4-mini-unprofiled.json
EXPECTED_SO=30e465268d539206082cfb8a48d07702
PORT=59998
if [ -e "$OUT" ]; then echo "R425-ABORT output directory exists: $OUT"; exit 2; fi
for path in "$REPO/harness/run.py" "$DEP/mlx_lm/generate.py" "$BOARD" "$SHIPPED" /var/tmp/r422_probe.py /var/tmp/r418_compare_shipped.py; do
  if [ ! -f "$path" ]; then echo "R425-ABORT missing=$path"; exit 3; fi
done
mkdir -p "$OUT"
SESSION=$OUT/session.log
: > "$SESSION"
export HOME=/home/andryo TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MLX_ROCM_PREFILL_CACHE_RELEASE=0
export ROCR_VISIBLE_DEVICES=0
export PYTHONPATH="$REPO/python:$DEP:$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages"
start_epoch=$(date +%s)
SRV_PID=
LOCKED=0
stop_server() {
  if [ -n "${SRV_PID:-}" ]; then kill "$SRV_PID" 2>/dev/null || true; wait "$SRV_PID" 2>/dev/null || true; SRV_PID=; fi
}
cleanup() {
  stop_server
  if [ "${LOCKED:-0}" = 1 ]; then flock -u 9; LOCKED=0; fi
}
trap cleanup EXIT
printf 'R425-START iso=%s out=%s hard_stop_s=900\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$OUT" | tee -a "$SESSION"
R425_REPO="$REPO" R425_BOARD_JSON="$BOARD" "$PY" "$SCRIPT_DIR/r425_tokenize.py" "$MODEL_SRC" "$OUT" >>"$SESSION" 2>&1
gate_rc=$?
if [ "$gate_rc" -ne 0 ]; then printf 'R425-GATE-FAIL rc=%s\n' "$gate_rc" | tee -a "$SESSION"; exit "$gate_rc"; fi
for path in "$MODEL_FILE" "$SOURCE_MODEL" "$SERVER"; do
  printf 'R425-FILE path=%s md5=%s\n' "$path" "$(md5sum "$path" | awk '{print $1}')" | tee -a "$SESSION"
done
printf 'R425-PR-LIB path=%s md5=%s\n' "$REPO/python/mlx/lib/libmlx.so" "$(md5sum "$REPO/python/mlx/lib/libmlx.so" | awk '{print $1}')" | tee -a "$SESSION"
exec 9>>"$LOCK"
if ! flock -n 9; then echo "R425-ABORT gpu lock held" | tee -a "$SESSION"; exit 4; fi
printf '%s\n' 'r425-answer-key-refresh' >&9
LOCKED=1
"$SERVER" -m "$MODEL_FILE" -ngl 99 -t 8 --port "$PORT" -v >"$OUT/server.log" 2>&1 &
SRV_PID=$!
ready=0
for server_i in $(seq 1 60); do
  if grep -q 'listening on' "$OUT/server.log" 2>/dev/null; then ready=1; break; fi
  if ! kill -0 "$SRV_PID" 2>/dev/null; then break; fi
  sleep 1
done
if [ "$ready" -ne 1 ]; then echo 'R425-ABORT reference server start' | tee -a "$SESSION"; exit 5; fi
R425_PROMPT_GATE="$OUT/tokenization-gate.json" R425_MODEL_FILE="$MODEL_FILE" R425_SOURCE_MODEL_FILE="$SOURCE_MODEL" R425_SERVER="$SERVER" R425_LLAMA_REPO="$LLAMA_REPO" \
  timeout 180 "$PY" "$SCRIPT_DIR/r425_reference.py" "$MODEL_SRC" "http://127.0.0.1:$PORT" "$OUT" >>"$SESSION" 2>&1
ref_rc=$?
stop_server
if [ "$ref_rc" -ne 0 ]; then printf 'R425-REFERENCE-FAIL rc=%s\n' "$ref_rc" | tee -a "$SESSION"; exit "$ref_rc"; fi
if [ $(( $(date +%s)-start_epoch )) -ge 840 ]; then echo 'R425-ABORT session bound before MLX' | tee -a "$SESSION"; exit 90; fi
R425_REPO="$REPO" R425_PROMPT_GATE="$OUT/tokenization-gate.json" R425_REPS=11 \
  timeout 240 "$PY" "$SCRIPT_DIR/r425_mlx.py" qwen35-4b "$MODEL_SRC" "$OUT" >>"$SESSION" 2>&1
mlx_rc=$?
if [ "$mlx_rc" -ne 0 ]; then printf 'R425-MLX-FAIL rc=%s\n' "$mlx_rc" | tee -a "$SESSION"; exit "$mlx_rc"; fi
if [ $(( $(date +%s)-start_epoch )) -ge 840 ]; then echo 'R425-ABORT session bound before phi4' | tee -a "$SESSION"; exit 90; fi
mkdir -p "$OUT/phi4-control"
R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$EXPECTED_SO" R70_BINARY_SOURCE=R425 R70_ENGINE_CHANGE=R425_ANSWER_KEY_REFRESH \
  R70_GEN_TOKENS=0 R70_OUTPUT_GATE=1 R70_REPS=2 R70_REQUIRE_RESIDENCY=0 \
  timeout 120 "$PY" /var/tmp/r422_probe.py phi4-mini "$PHI_MODEL" "$OUT/phi4-control" unprofiled >>"$SESSION" 2>&1
phi_rc=$?
if [ "$phi_rc" -ne 0 ]; then printf 'R425-PHI4-FAIL rc=%s\n' "$phi_rc" | tee -a "$SESSION"; exit "$phi_rc"; fi
python3 /var/tmp/r418_compare_shipped.py "$SHIPPED" "$OUT/phi4-control/phi4-mini-unprofiled.json" | tee -a "$OUT/output-gate.log"
compare_rc=${PIPESTATUS[0]}
if [ "$compare_rc" -ne 0 ]; then printf 'R425-OUTPUT-GATE-FAIL rc=%s\n' "$compare_rc" | tee -a "$SESSION"; exit "$compare_rc"; fi
printf 'R425-DONE iso=%s active_card_elapsed_s=%s rc=0\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(( $(date +%s)-start_epoch ))" | tee -a "$SESSION"
cleanup
trap - EXIT
exit 0
