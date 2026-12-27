#!/bin/bash
set -u
export TMPDIR=/var/tmp
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=${R158_ROOT:-$HOME/r158-reference-sweep}
CAP_S=${R158_CAP_S:-120}
PORT_BASE=${R158_PORT_BASE:-60100}
PY=${R158_PYTHON:-/usr/bin/python3}
PROFILER=${R158_PROFILER:-<GUEST_MODELS>/radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3}
SERVER=${R158_SERVER:-$HOME/llama.cpp/build-rocm/bin/llama-server}
GGUF=${R158_GGUF:-$HOME/.cache/huggingface/hub/models--unsloth--Phi-4-mini-instruct-GGUF/snapshots/78eb92a46fc37e6b524df991ed9aca9bc6aa7b80/Phi-4-mini-instruct.Q8_0.gguf}
PROMPT_DIR=${R158_PROMPT_DIR:-$ROOT/prompts}
EXPECTED_SERVER_MD5=3c1f5c632b780f3ec521526ed8a96f6b
EXPECTED_GGUF_MD5=638ab78d9a60d636c768b0f0dbf9dcf7
EXPECTED_PROFILER_MD5=132cb6a860aa84f0457251da97f6aa73
mkdir -p "$ROOT/raw" "$ROOT/logs" "$ROOT/traces" "$ROOT/results" "$ROOT/runs"
if [ -e "$ROOT/session.env" ] || [ -e "$ROOT/analysis.json" ]; then
  printf '%s\n' 'R158-ABORT prior session output present' | tee "$ROOT/logs/abort.log"
  exit 2
fi
START=$(date +%s)
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
FAILED=0
SRVPID=""
CURRENT_PORT=""
LOCKED=0
log() { printf '%s\n' "$*" | tee -a "$ROOT/session.log"; }
remaining() { echo $((CAP_S - ($(date +%s) - START))); }
md5() { md5sum "$1" | awk '{print $1}'; }
stop_server() {
  if [ -n "$SRVPID" ]; then
    if [ -n "$CURRENT_PORT" ]; then pkill -TERM -x llama-server 2>/dev/null || true; fi
    for _ in $(seq 1 50); do
      if ! kill -0 "$SRVPID" 2>/dev/null; then break; fi
      sleep 0.1
    done
    kill -TERM "$SRVPID" 2>/dev/null || true
    for _ in $(seq 1 20); do
      if ! kill -0 "$SRVPID" 2>/dev/null; then break; fi
      sleep 0.1
    done
    kill -KILL "$SRVPID" 2>/dev/null || true
    wait "$SRVPID" 2>/dev/null || true
    SRVPID=""
    CURRENT_PORT=""
  fi
}
cleanup() {
  rc=$?
  stop_server
  if [ "$LOCKED" = 1 ]; then flock -u 9; LOCKED=0; fi
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  done_epoch=$(date +%s)
  {
    printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\n' "$START_ISO" "$START" "$done_iso" "$done_epoch"
    printf 'elapsed_s=%s\nfailed=%s\nrc=%s\ncap_s=%s\nbuild=false\nproduct_change=NONE\ngpu_used=true\n' "$((done_epoch - START))" "$FAILED" "$rc" "$CAP_S"
  } >"$ROOT/session.env"
  log "R158-SESSION-DONE iso=$done_iso epoch=$done_epoch elapsed_s=$((done_epoch - START)) failed=$FAILED rc=$rc"
}
trap cleanup EXIT
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
ulimit -c 0
exec 9>>$HOME/gpu.lock.1
if ! flock -n 9; then FAILED=1; log 'R158-ABORT gpu.lock.1 held'; exit 1; fi
LOCKED=1
printf 'r158-reference-shape-sweep\n' >&9
for path in "$PY" "$PROFILER" "$SERVER" "$GGUF" "$SCRIPT_DIR/r158_client.py" "$SCRIPT_DIR/r158_analyze.py"; do
  [ -e "$path" ] || { FAILED=1; log "R158-ABORT missing=$path"; exit 1; }
done
for length in 489 978 1467; do
  [ -e "$PROMPT_DIR/phi4-$length.json" ] || { FAILED=1; log "R158-ABORT missing_prompt=$PROMPT_DIR/phi4-$length.json"; exit 1; }
done
SERVER_MD5=$(md5 "$SERVER")
GGUF_MD5=$(md5 "$GGUF")
PROFILER_MD5=$(md5 "$PROFILER")
[ "$SERVER_MD5" = "$EXPECTED_SERVER_MD5" ] || { FAILED=1; log 'R158-ABORT server_md5_mismatch'; exit 1; }
[ "$GGUF_MD5" = "$EXPECTED_GGUF_MD5" ] || { FAILED=1; log 'R158-ABORT gguf_md5_mismatch'; exit 1; }
[ "$PROFILER_MD5" = "$EXPECTED_PROFILER_MD5" ] || { FAILED=1; log 'R158-ABORT profiler_md5_mismatch'; exit 1; }
{
  printf 'server_md5=%s\ngguf_md5=%s\nprofiler_md5=%s\nthreads=8\nngl=99\nform=prompt_only_max_tokens_1\n' "$SERVER_MD5" "$GGUF_MD5" "$PROFILER_MD5"
  for length in 489 978 1467; do
    sha=$("$PY" -c 'import hashlib,json,sys; d=json.load(open(sys.argv[1])); print(hashlib.sha256(" ".join(map(str,d["ids"])).encode()).hexdigest())' "$PROMPT_DIR/phi4-$length.json")
    printf 'prompt_%s_sha256=%s\n' "$length" "$sha"
  done
  printf 'work_model=2*24*128*prompt_n^2*31\nlayers=32\nheads=24\nhead_dim=128\nwork_launches=31\n'
} >"$ROOT/provenance.env"
: >"$ROOT/command.txt"
log "R158-START iso=$START_ISO epoch=$START cap_s=$CAP_S port_base=$PORT_BASE"
log "R158-PROVENANCE server_md5=$SERVER_MD5 gguf_md5=$GGUF_MD5 profiler_md5=$PROFILER_MD5 threads=8"
run_length() {
  length=$1
  left=$(remaining)
  if [ "$left" -le 0 ]; then FAILED=1; log "R158-CAP-STOP length=$length"; return 124; fi
  run_dir="$ROOT/runs/$length"
  if [ -d "$run_dir" ] && [ -n "$(find "$run_dir" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
    log "R158-RUN-ABORT output_dir_nonempty dir=$run_dir"
    return 2
  fi
  mkdir -p "$run_dir/raw" "$run_dir/traces" "$run_dir/logs"
  log "R158-RUN-OUTPUT dir=$run_dir"
  port=$((PORT_BASE + length))
  CURRENT_PORT=$port
  trace="$run_dir/traces"
  logfile="$run_dir/logs/server.log"
  out="$run_dir/raw/reference.json"
  client_log="$run_dir/logs/client.log"
  cmd=("$PROFILER" --kernel-trace true --output-format csv --output-directory "$trace" -- "$SERVER" -m "$GGUF" -ngl 99 -t 8 --port "$port" -v)
  printf 'length=%s command=' "$length" >>"$ROOT/command.txt"
  printf '%q ' "${cmd[@]}" >>"$ROOT/command.txt"
  printf '\n' >>"$ROOT/command.txt"
  log "R158-RUN-START length=$length iso=$(date -u +%Y-%m-%dT%H:%M:%SZ) port=$port form=prompt_only_max_tokens_1"
  left=$(remaining)
  timeout "$left" "${cmd[@]}" >"$logfile" 2>&1 &
  SRVPID=$!
  ready=0
  for _ in $(seq 1 60); do
    if grep -q 'listening on' "$logfile" 2>/dev/null; then ready=1; break; fi
    if ! kill -0 "$SRVPID" 2>/dev/null; then break; fi
    sleep 1
  done
  if [ "$ready" -ne 1 ]; then
    stop_server
    FAILED=1
    log "R158-RUN-DONE length=$length rc=1 error=server_not_ready"
    return 1
  fi
  left=$(remaining)
  if [ "$left" -le 0 ]; then stop_server; FAILED=1; log "R158-CAP-STOP length=$length"; return 124; fi
  printf 'length=%s command=' "$length" >>"$ROOT/command.txt"
  printf '%q ' "$PY" "$SCRIPT_DIR/r158_client.py" "http://127.0.0.1:$port" "$out" 10 "$PROMPT_DIR/phi4-$length.json" >>"$ROOT/command.txt"
  printf '\n' >>"$ROOT/command.txt"
  timeout "$left" "$PY" "$SCRIPT_DIR/r158_client.py" "http://127.0.0.1:$port" "$out" 10 "$PROMPT_DIR/phi4-$length.json" >"$client_log" 2>&1
  rc=$?
  printf '%s\n' "$rc" >"$run_dir/logs/client.rc"
  stop_server
  if [ "$rc" -ne 0 ]; then FAILED=1; log "R158-RUN-DONE length=$length rc=$rc"; return "$rc"; fi
  "$PY" "$SCRIPT_DIR/r158_analyze.py" "$ROOT" --only "$length" >"$run_dir/logs/analyze.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ]; then
    FAILED=1
    "$PY" "$SCRIPT_DIR/r158_analyze.py" "$ROOT" >"$ROOT/logs/final-analyze.log" 2>&1 || true
    log "R158-GATE-STOP length=$length rc=$rc"
    return "$rc"
  fi
  log "R158-RUN-DONE length=$length rc=0 gate=PASS"
  return 0
}
for length in 489 978 1467; do
  run_length "$length" || { FAILED=1; break; }
done
"$PY" "$SCRIPT_DIR/r158_analyze.py" "$ROOT" >"$ROOT/logs/final-analyze.log" 2>&1 || FAILED=1
exit "$FAILED"
