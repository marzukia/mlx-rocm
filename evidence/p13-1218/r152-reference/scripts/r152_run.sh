#!/bin/bash
set -u
export TMPDIR=/var/tmp
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=${R152_ROOT:-$HOME/r152-reference}
CAP_S=${R152_CAP_S:-180}
PORT_BASE=${R152_PORT_BASE:-59994}
PY=${R152_PYTHON:-/usr/bin/python3}
PROFILER=${R152_PROFILER:-<GUEST_MODELS>/radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3}
SERVER=${R152_SERVER:-$HOME/llama.cpp/build-rocm/bin/llama-server}
CLI=${R152_CLI:-$HOME/llama.cpp/build-rocm/bin/llama-cli}
GGUF=${R152_GGUF:-$HOME/.cache/huggingface/hub/models--lmstudio-community--Llama-3.2-3B-Instruct-GGUF/snapshots/c91307b5cf18c8106b1f8a6218c26ae4dbfee472/Llama-3.2-3B-Instruct-Q4_K_M.gguf}
PROMPT_JSON=${R152_PROMPT_JSON:-$ROOT/llama32-prompt.json}
PROMPT_TEXT=${R152_PROMPT_TEXT:-$ROOT/identity_prompt.txt}
mkdir -p "$ROOT/raw" "$ROOT/logs" "$ROOT/traces"
if [ -e "$ROOT/session.env" ] || [ -e "$ROOT/analysis.json" ]; then
  printf '%s\n' 'R152-ABORT prior session output present' | tee "$ROOT/logs/abort.log"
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
  log "R152-SESSION-DONE iso=$done_iso epoch=$done_epoch elapsed_s=$((done_epoch - START)) failed=$FAILED rc=$rc"
}
trap cleanup EXIT
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
ulimit -c 0
exec 9>>$HOME/gpu.lock.1
if ! flock -n 9; then FAILED=1; log 'R152-ABORT gpu.lock.1 held'; exit 1; fi
LOCKED=1
printf 'r146-reference\n' >&9
for path in "$PY" "$PROFILER" "$SERVER" "$CLI" "$GGUF" "$PROMPT_JSON" "$PROMPT_TEXT" "$SCRIPT_DIR/r152_client.py" "$SCRIPT_DIR/r152_anchor_form.py"; do
  [ -e "$path" ] || { FAILED=1; log "R152-ABORT missing=$path"; exit 1; }
done
PROFILER_MD5=$(md5 "$PROFILER")
SERVER_MD5=$(md5 "$SERVER")
CLI_MD5=$(md5 "$CLI")
GGUF_MD5=$(md5 "$GGUF")
PROMPT_ID_SHA=$("$PY" -c 'import hashlib,json,sys; d=json.load(open(sys.argv[1])); print(hashlib.sha256(" ".join(map(str,d["ids"])).encode()).hexdigest())' "$PROMPT_JSON")
PROMPT_TEXT_SHA=$(sha256sum "$PROMPT_TEXT" | awk '{print $1}')
{
  printf 'profiler_md5=%s\nserver_md5=%s\ncli_md5=%s\ngguf_md5=%s\nprompt_id_sha256=%s\nprompt_text_sha256=%s\n' "$PROFILER_MD5" "$SERVER_MD5" "$CLI_MD5" "$GGUF_MD5" "$PROMPT_ID_SHA" "$PROMPT_TEXT_SHA"
  printf 'anchor_expected_tok_s=8448.6\nanchor_tolerance=0.05\nprofiled_form=prompt_only_max_tokens_1\nanchor_form=generation_attached_cli_n512_threads8\n'
} >"$ROOT/provenance.env"
: >"$ROOT/command.txt"
log "R152-START iso=$START_ISO epoch=$START cap_s=$CAP_S port_base=$PORT_BASE"
log "R152-PROVENANCE profiler_md5=$PROFILER_MD5 server_md5=$SERVER_MD5 cli_md5=$CLI_MD5 gguf_md5=$GGUF_MD5 prompt_id_sha256=$PROMPT_ID_SHA prompt_text_sha256=$PROMPT_TEXT_SHA"
stop_server() {
  if [ -n "$SRVPID" ]; then
    pkill -TERM -x llama-server 2>/dev/null || true
    for _ in $(seq 1 50); do
      if ! kill -0 "$SRVPID" 2>/dev/null; then break; fi
      sleep 0.1
    done
    kill "$SRVPID" 2>/dev/null || true
    wait "$SRVPID" 2>/dev/null || true
    SRVPID=""
  fi
}
run_profiled() {
  mode=$1
  port=$((PORT_BASE + $2))
  left=$(remaining)
  if [ "$left" -le 0 ]; then FAILED=1; log "R152-RUN-DONE mode=$mode rc=124 cap_stop=true"; return 124; fi
  trace="$ROOT/traces/$mode"
  mkdir -p "$trace"
  logfile="$ROOT/logs/reference-$mode-server.log"
  out="$ROOT/raw/reference-$mode.json"
  client_log="$ROOT/logs/reference-$mode-client.log"
  cmd=("$PROFILER" --kernel-trace true --output-format csv --output-directory "$trace" -- "$SERVER" -m "$GGUF" -ngl 99 -t 8 --port "$port" -v)
  printf 'mode=%s command=' "$mode" >>"$ROOT/command.txt"
  printf '%q ' "${cmd[@]}" >>"$ROOT/command.txt"
  printf '\n' >>"$ROOT/command.txt"
  log "R152-RUN-START mode=$mode iso=$(date -u +%Y-%m-%dT%H:%M:%SZ) port=$port form=prompt_only_max_tokens_1"
  timeout "$left" "${cmd[@]}" >"$logfile" 2>&1 &
  SRVPID=$!
  ready=0
  for _ in $(seq 1 60); do
    if grep -q 'listening on' "$logfile" 2>/dev/null; then ready=1; break; fi
    if ! kill -0 "$SRVPID" 2>/dev/null; then break; fi
    sleep 1
  done
  if [ "$ready" -ne 1 ]; then
    stop_server "$port"
    FAILED=1
    log "R152-RUN-DONE mode=$mode rc=1 error=server_not_ready"
    return 1
  fi
  left=$(remaining)
  printf 'mode=%s command=' "$mode" >>"$ROOT/command.txt"
  printf '%q ' "$PY" "$SCRIPT_DIR/r152_client.py" "http://127.0.0.1:$port" "$out" 10 "$PROMPT_JSON" >>"$ROOT/command.txt"
  printf '\n' >>"$ROOT/command.txt"
  "$PY" "$SCRIPT_DIR/r152_client.py" "http://127.0.0.1:$port" "$out" 10 "$PROMPT_JSON" >"$client_log" 2>&1
  rc=$?
  printf '%s\n' "$rc" >"$ROOT/logs/reference-$mode-client.rc"
  stop_server "$port"
  if [ "$rc" -ne 0 ]; then FAILED=1; fi
  log "R152-RUN-DONE mode=$mode iso=$(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$rc output=$out"
  return "$rc"
}
run_anchor_form() {
  left=$(remaining)
  if [ "$left" -le 0 ]; then FAILED=1; log 'R152-RUN-DONE mode=anchor-form rc=124 cap_stop=true'; return 124; fi
  out="$ROOT/raw/anchor-form"
  mkdir -p "$out"
  logfile="$out/run.log"
  prompt_value=$(cat "$PROMPT_TEXT")
  cmd=("$CLI" -m "$GGUF" -p "$prompt_value" -n 512 --temp 0 -ngl 99 -t 8 -v)
  printf 'mode=anchor-form command=' >>"$ROOT/command.txt"
  printf '%q ' "${cmd[@]}" >>"$ROOT/command.txt"
  printf '\n' >>"$ROOT/command.txt"
  log "R152-RUN-START mode=anchor-form iso=$(date -u +%Y-%m-%dT%H:%M:%SZ) form=generation_attached_cli_n512_threads8"
  timeout "$left" "${cmd[@]}" </dev/null >"$logfile" 2>&1
  rc=$?
  printf '%s\n' "$rc" >"$out/rc"
  if [ "$rc" -eq 0 ]; then
    "$PY" "$SCRIPT_DIR/r152_anchor_form.py" "$logfile" "$out/result.json" >"$ROOT/logs/anchor-form-result.log" 2>&1
    rc=$?
  fi
  if [ "$rc" -ne 0 ]; then FAILED=1; fi
  log "R152-RUN-DONE mode=anchor-form iso=$(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$rc output=$out/result.json"
  return "$rc"
}
run_profiled profiled-a 0 || FAILED=1
if [ "${R152_SKIP_ANCHOR_FORM:-0}" = 1 ]; then
  log 'R152-ANCHOR-FORM-SKIP reason=preserved_attempt2'
else
  run_anchor_form || FAILED=1
fi
exit "$FAILED"
