#!/bin/bash
set -u
ROOT=${R87_ROOT:-$HOME/r87-attempt1}
CAP_S=180
START=$(date +%s)
PROFILER=$HOME/models/radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3
PY=$HOME/r62-attempt1/venv/bin/python
REPO=$HOME/r72-packed-read-v2
MODEL=$HOME/models/Phi-4-mini-instruct-q8full
GGUF=$HOME/.cache/huggingface/hub/models--unsloth--Phi-4-mini-instruct-GGUF/snapshots/78eb92a46fc37e6b524df991ed9aca9bc6aa7b80/Phi-4-mini-instruct.Q8_0.gguf
SERVER=$HOME/llama.cpp/build-rocm/bin/llama-server
PORT=59987
export R87_REPO="$REPO" R87_MODEL_SRC="$MODEL" PYTHONPATH=$HOME/r72-attempt2/candidate-python
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
ulimit -c 0
mkdir -p "$ROOT/raw" "$ROOT/logs" "$ROOT/trace-fix" "$ROOT/trace-reference"
if [ -e "$ROOT/session.log" ] || [ -e "$ROOT/provenance.json" ] || [ -e "$ROOT/results.json" ] || [ -e "$ROOT/session.env" ]; then
  echo "R87-ABORT prior session output present" | tee "$ROOT/logs/abort.log"
  exit 2
fi
exec 9>$HOME/gpu.lock.1
if ! flock -n 9; then
  echo 'R87-ABORT gpu.lock.1 held' | tee "$ROOT/logs/abort.log"
  exit 4
fi
LOCKED=1
SRVPID=""
cleanup() {
  if [ -n "$SRVPID" ]; then kill "$SRVPID" 2>/dev/null || true; wait "$SRVPID" 2>/dev/null || true; SRVPID=""; fi
  if [ "${LOCKED:-0}" = 1 ]; then flock -u 9; LOCKED=0; fi
}
trap cleanup EXIT
remaining() { echo $((CAP_S - ($(date +%s) - START))); }
md5() { md5sum "$1" | awk '{print $1}'; }
PROFILER_MD5=$(md5 "$PROFILER")
FIX_MD5=$(md5 $HOME/r72-attempt2/candidate-python/mlx/lib/libmlx.so)
SERVER_MD5=$(md5 "$SERVER")
GGUF_MD5=$(md5 "$GGUF")
FIX_HEAD=$(git -C "$REPO" rev-parse HEAD)
{
  echo "R87-START $(date -u +%Y-%m-%dT%H:%M:%SZ) cap_s=$CAP_S"
  echo "R87-PROFILER path=$PROFILER md5=$PROFILER_MD5"
  echo "R87-FIX wheel_md5=$FIX_MD5 repo_head=$FIX_HEAD"
  echo "R87-REFERENCE server_md5=$SERVER_MD5 gguf_md5=$GGUF_MD5"
  echo 'R87-PROFILER-BANNER'
} > "$ROOT/session.log"
"$PROFILER" --version >> "$ROOT/session.log" 2>&1
python3 - "$ROOT/provenance.json" "$PROFILER" "$PROFILER_MD5" "$FIX_MD5" "$SERVER_MD5" "$GGUF_MD5" "$FIX_HEAD" <<'PY'
import json,sys
path,profiler,profiler_md5,fix_md5,server_md5,gguf_md5,head=sys.argv[1:]
json.dump({
  'profiler_path': profiler,
  'profiler_md5': profiler_md5,
  'fix_wheel_md5': fix_md5,
  'reference_server_md5': server_md5,
  'gguf_md5': gguf_md5,
  'fix_repo_head': head,
  'cap_s': 180,
},open(path,'w'),indent=2,sort_keys=True)
PY
FAILED=0
if ! grep -q rocprofv3 "$ROOT/session.log"; then FAILED=1; fi
if [ "$FAILED" -eq 0 ]; then
  "$PY" "$ROOT/r87_make_prompt.py" "$ROOT/prompt.json" > "$ROOT/logs/prompt.log" 2>&1 || FAILED=1
fi
run_fix() {
  mode=$1
  left=$(remaining)
  if [ "$left" -le 0 ]; then return 124; fi
  out="$ROOT/raw/fix-$mode"
  log="$ROOT/logs/fix-$mode.log"
  if [ "$mode" = unprofiled ]; then
    timeout "$left" env R70_REPO="$REPO" R70_EXPECTED_SO_MD5=6552c32444b5a7a4edced958511af1e9 R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=1 R70_BINARY_SOURCE=R87_fix_unprofiled \
      "$PY" "$ROOT/r70_probe.py" phi4-mini "$MODEL" "$out" unprofiled > "$log" 2>&1
  else
    timeout "$left" env R70_REPO="$REPO" R70_EXPECTED_SO_MD5=6552c32444b5a7a4edced958511af1e9 R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=1 R70_BINARY_SOURCE=R87_fix_profiled \
      "$PROFILER" --kernel-trace -d "$ROOT/trace-fix" -f csv -- "$PY" "$ROOT/r70_probe.py" phi4-mini "$MODEL" "$out" unprofiled > "$log" 2>&1
  fi
  rc=$?
  printf '%s\n' "$rc" > "$ROOT/logs/fix-$mode.rc"
  echo "R87-FIX-$mode rc=$rc" >> "$ROOT/session.log"
  return "$rc"
}
start_server() {
  mode=$1
  left=$(remaining)
  if [ "$left" -le 0 ]; then return 124; fi
  log="$ROOT/logs/reference-$mode-server.log"
  if [ "$mode" = profiled ]; then
    timeout "$left" "$PROFILER" --kernel-trace -d "$ROOT/trace-reference" -f csv -- "$SERVER" -m "$GGUF" -ngl 99 -t 8 --port "$PORT" -v > "$log" 2>&1 &
  else
    timeout "$left" "$SERVER" -m "$GGUF" -ngl 99 -t 8 --port "$PORT" -v > "$log" 2>&1 &
  fi
  SRVPID=$!
  for _ in $(seq 1 60); do
    if grep -q 'listening on' "$log" 2>/dev/null; then return 0; fi
    if ! kill -0 "$SRVPID" 2>/dev/null; then return 1; fi
    sleep 1
  done
  return 1
}
stop_server() {
  if [ -n "$SRVPID" ]; then
    pkill -TERM -f "llama-server.*--port $PORT" 2>/dev/null || true
    kill "$SRVPID" 2>/dev/null || true
    wait "$SRVPID" 2>/dev/null || true
    SRVPID=""
  fi
}
run_reference() {
  mode=$1
  if ! start_server "$mode"; then stop_server; return 1; fi
  left=$(remaining)
  if [ "$left" -le 0 ]; then stop_server; return 124; fi
  "$PY" "$ROOT/r87_reference_client.py" "http://127.0.0.1:$PORT" "$ROOT/raw/reference-$mode.json" 10 "$ROOT/prompt.json" > "$ROOT/logs/reference-$mode-client.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" > "$ROOT/logs/reference-$mode-client.rc"
  stop_server
  echo "R87-REFERENCE-$mode rc=$rc" >> "$ROOT/session.log"
  return "$rc"
}
if [ "$FAILED" -eq 0 ]; then run_fix unprofiled || FAILED=1; fi
if [ "$FAILED" -eq 0 ]; then run_fix profiled || FAILED=1; fi
if [ "$FAILED" -eq 0 ]; then run_reference unprofiled || FAILED=1; fi
if [ "$FAILED" -eq 0 ]; then run_reference profiled || FAILED=1; fi
if [ "$FAILED" -eq 0 ]; then
  "$PY" "$ROOT/r87_analyze.py" "$ROOT" > "$ROOT/logs/analyze.log" 2>&1 || FAILED=1
fi
DONE=$(date +%s)
ELAPSED=$((DONE - START))
printf 'start_epoch=%s\ndone_epoch=%s\nmachine_time_s=%s\ncap_s=%s\nfailed=%s\n' "$START" "$DONE" "$ELAPSED" "$CAP_S" "$FAILED" > "$ROOT/session.env"
if [ "$FAILED" -ne 0 ]; then
  printf 'STATUS: R87_RUN_OR_ANALYZER_FAIL\nPARTITION_WITHHELD=true\nPERCENTAGE=NONE WALL_SENTENCE=NONE PR_CHANGE=NONE BUILD=NONE DECODE_FROZEN=true\n' > "$ROOT/terminal.md"
fi
echo "R87-DONE rc=$FAILED elapsed_s=$ELAPSED" >> "$ROOT/session.log"
exit "$FAILED"
