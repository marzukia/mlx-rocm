#!/bin/bash
set -u
export TMPDIR=/var/tmp
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=${R143_ROOT:-$HOME/r143-reference}
CAP_S=180
PORT=${R143_PORT:-59993}
PY=${R143_PYTHON:-/usr/bin/python3}
PROFILER=${R143_PROFILER-/mnt/"models"/radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3}
SERVER=${R143_SERVER:-$HOME/llama.cpp/build-rocm/bin/llama-server}
GGUF=${R143_GGUF:-$HOME/.cache/huggingface/hub/models--unsloth--Phi-4-mini-instruct-GGUF/snapshots/78eb92a46fc37e6b524df991ed9aca9bc6aa7b80/Phi-4-mini-instruct.Q8_0.gguf}
PROMPT=${R143_PROMPT_JSON:-$ROOT/phi4-prompt.json}
mkdir -p "$ROOT/raw" "$ROOT/logs" "$ROOT/traces"
if [ -e "$ROOT/session.env" ] || [ -e "$ROOT/analysis.json" ]; then
  printf '%s\n' 'R143-ABORT prior session output present' | tee "$ROOT/logs/abort.log"
  exit 2
fi
START=$(date +%s)
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
FAILED=0
SRVPID=""
LOCKED=0
log() { printf '%s\n' "$*" | tee -a "$ROOT/session.log"; }
remaining() { echo $((CAP_S - ($(date +%s) - START))); }
md5() { md5sum "$1" | awk '{print $1}'; }
cleanup() {
  rc=$?
  if [ -n "$SRVPID" ]; then kill "$SRVPID" 2>/dev/null || true; wait "$SRVPID" 2>/dev/null || true; SRVPID=""; fi
  if [ "$LOCKED" = 1 ]; then flock -u 9; LOCKED=0; fi
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  done_epoch=$(date +%s)
  {
    printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\n' "$START_ISO" "$START" "$done_iso" "$done_epoch"
    printf 'elapsed_s=%s\nfailed=%s\nrc=%s\ncap_s=%s\nbuild=false\nproduct_change=NONE\n' "$((done_epoch - START))" "$FAILED" "$rc" "$CAP_S"
  } >"$ROOT/session.env"
  log "R143-SESSION-DONE iso=$done_iso epoch=$done_epoch elapsed_s=$((done_epoch - START)) failed=$FAILED rc=$rc"
}
trap cleanup EXIT
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
ulimit -c 0
exec 9>>$HOME/gpu.lock.1
if ! flock -n 9; then FAILED=1; log 'R143-ABORT gpu.lock.1 held'; exit 1; fi
LOCKED=1
printf 'r143-reference\n' >&9
for path in "$PY" "$PROFILER" "$SERVER" "$GGUF" "$PROMPT" "$SCRIPT_DIR/r143_client.py" "$SCRIPT_DIR/r143_anchor.py" "$SCRIPT_DIR/r143_analyze.py"; do
  [ -e "$path" ] || { FAILED=1; log "R143-ABORT missing=$path"; exit 1; }
done
PROFILER_MD5=$(md5 "$PROFILER")
SERVER_MD5=$(md5 "$SERVER")
GGUF_MD5=$(md5 "$GGUF")
PROMPT_SHA=$("$PY" -c 'import hashlib,json,sys; d=json.load(open(sys.argv[1])); print(hashlib.sha256(" ".join(map(str,d["ids"])).encode()).hexdigest())' "$PROMPT")
{
  printf 'profiler_md5=%s\nserver_md5=%s\ngguf_md5=%s\nprompt_sha256=%s\n' "$PROFILER_MD5" "$SERVER_MD5" "$GGUF_MD5" "$PROMPT_SHA"
  printf 'anchor_expected_tok_s=9609.1\nanchor_tolerance=0.05\nrequest_form=prompt_only_max_tokens_1\n'
} >"$ROOT/provenance.env"
: >"$ROOT/command.txt"
log "R143-START iso=$START_ISO epoch=$START cap_s=$CAP_S port=$PORT"
log "R143-PROVENANCE profiler_md5=$PROFILER_MD5 server_md5=$SERVER_MD5 gguf_md5=$GGUF_MD5 prompt_sha256=$PROMPT_SHA"
stop_server() {
  if [ -n "$SRVPID" ]; then
    pkill -TERM -f "llama-server.*--port $PORT" 2>/dev/null || true
    kill "$SRVPID" 2>/dev/null || true
    wait "$SRVPID" 2>/dev/null || true
    SRVPID=""
  fi
}
start_server() {
  mode=$1
  trace=$2
  left=$(remaining)
  if [ "$left" -le 0 ]; then return 124; fi
  mkdir -p "$trace"
  logfile="$ROOT/logs/reference-$mode-server.log"
  if [ "$mode" = unprofiled ]; then
    cmd=("$SERVER" -m "$GGUF" -ngl 99 -t 8 --port "$PORT" -v)
  else
    cmd=("$PROFILER" --kernel-trace -d "$trace" -f csv -- "$SERVER" -m "$GGUF" -ngl 99 -t 8 --port "$PORT" -v)
  fi
  printf 'mode=%s command=' "$mode" >>"$ROOT/command.txt"
  printf '%q ' "${cmd[@]}" >>"$ROOT/command.txt"
  printf '\n' >>"$ROOT/command.txt"
  log "R143-COMMAND mode=$mode command=$*"
  timeout "$left" "${cmd[@]}" >"$logfile" 2>&1 &
  SRVPID=$!
  for _ in $(seq 1 60); do
    if grep -q 'listening on' "$logfile" 2>/dev/null; then return 0; fi
    if ! kill -0 "$SRVPID" 2>/dev/null; then return 1; fi
    sleep 1
  done
  return 1
}
run_reference() {
  mode=$1
  trace="$ROOT/traces/$mode"
  if ! start_server "$mode" "$trace"; then stop_server; return 1; fi
  left=$(remaining)
  if [ "$left" -le 0 ]; then stop_server; return 124; fi
  out="$ROOT/raw/reference-$mode.json"
  client_log="$ROOT/logs/reference-$mode-client.log"
  printf 'mode=%s command=' "$mode" >>"$ROOT/command.txt"
  printf '%q ' "$PY" "$SCRIPT_DIR/r143_client.py" "http://127.0.0.1:$PORT" "$out" 10 "$PROMPT" >>"$ROOT/command.txt"
  printf '\n' >>"$ROOT/command.txt"
  "$PY" "$SCRIPT_DIR/r143_client.py" "http://127.0.0.1:$PORT" "$out" 10 "$PROMPT" >"$client_log" 2>&1
  rc=$?
  printf '%s\n' "$rc" >"$ROOT/logs/reference-$mode-client.rc"
  stop_server
  log "R143-REFERENCE-$mode rc=$rc"
  return "$rc"
}
run_reference unprofiled || FAILED=1
if [ "$FAILED" -eq 0 ]; then
  "$PY" "$SCRIPT_DIR/r143_anchor.py" "$ROOT/raw/reference-unprofiled.json" "$ROOT/anchor.json" >"$ROOT/logs/anchor.log" 2>&1 || FAILED=1
fi
if [ "$FAILED" -eq 0 ]; then run_reference profiled-a || FAILED=1; fi
if [ "$FAILED" -eq 0 ]; then run_reference profiled-b || FAILED=1; fi
"$PY" "$SCRIPT_DIR/r143_analyze.py" "$ROOT" >"$ROOT/logs/analyze.log" 2>&1 || FAILED=1
cat "$ROOT/logs/anchor.log" 2>/dev/null || true
cat "$ROOT/logs/analyze.log" 2>/dev/null || true
exit "$FAILED"
