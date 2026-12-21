#!/bin/bash
set -u
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export TMPDIR=/var/tmp
A=${R153_ARTIFACT_DIR:-$HOME/r153-attempt1}
W=${R153_SOURCE_DIR:-$HOME/r144-window}
OUT=${R153_OUT:-$HOME/r153-attention}
PYROOT=$A/venv/lib/python3.14/site-packages
DEPS=$A/deps
PY=$A/venv/bin/python
PROBE=$SCRIPT_DIR/r153_probe.py
PROFILER=${R153_PROFILER:-<GUEST_MODELS>/radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3}
MODEL=${R153_MODEL:-$HOME/models/Phi-4-mini-instruct-q8full}
PROMPT=${R153_PROMPT_JSON:-$HOME/r149-attention/phi4-prompt.json}
CAP_S=${R153_CAP_S:-300}
REPS=${R153_REPS:-4}
EXPECTED_MD5=d1e936ff4f1df78e38c46354023ea8e1
EXPECTED_HEAD=226039ca11b4d5e206bfad8ba7f80c86e0a93f57
mkdir -p "$OUT/raw" "$OUT/logs" "$OUT/results" "$OUT/traces"
if [ -e "$OUT/session.env" ]; then
  printf '%s\n' 'R153-ABORT prior session output present' | tee "$OUT/logs/abort.log"
  exit 2
fi
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
START_EPOCH=$(date +%s)
FAILED=0
log() { printf '%s\n' "$*" | tee -a "$OUT/session.log"; }
finish() {
  rc=$?
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  done_epoch=$(date +%s)
  {
    printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\n' "$START_ISO" "$START_EPOCH" "$done_iso" "$done_epoch"
    printf 'elapsed_s=%s\nfailed=%s\nrc=%s\nwheel_md5=%s\nsource_head=%s\nbuild=true\nproduct_change=PACKED_OPT_IN\ngpu_used=true\n' "$((done_epoch - START_EPOCH))" "$FAILED" "$rc" "$EXPECTED_MD5" "$EXPECTED_HEAD"
  } >"$OUT/session.env"
  log "R153-SESSION-DONE iso=$done_iso epoch=$done_epoch elapsed_s=$((done_epoch - START_EPOCH)) failed=$FAILED rc=$rc"
}
trap finish EXIT
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PYROOT:$DEPS" R70_EXPECTED_SO_MD5="$EXPECTED_MD5" ROCR_VISIBLE_DEVICES=0
ulimit -c 0
exec 9>>$HOME/gpu.lock.1
if ! flock -n 9; then FAILED=1; log 'R153-ABORT gpu.lock.1 held'; exit 1; fi
printf 'r153-attention\n' >&9
for path in "$PY" "$PROFILER" "$PYROOT/mlx/lib/libmlx.so" "$MODEL" "$PROMPT" "$PROBE"; do
  [ -e "$path" ] || { FAILED=1; log "R153-ABORT missing=$path"; exit 1; }
done
actual_md5=$(md5sum "$PYROOT/mlx/lib/libmlx.so" | cut -d' ' -f1)
[ "$actual_md5" = "$EXPECTED_MD5" ] || { FAILED=1; log "R153-ABORT wheel_mismatch=$actual_md5"; exit 1; }
actual_head=$(git -C "$W" rev-parse HEAD)
[ "$actual_head" = "$EXPECTED_HEAD" ] || { FAILED=1; log "R153-ABORT source_head_mismatch=$actual_head"; exit 1; }
[ -z "$(git -C "$W" status --porcelain)" ] || { FAILED=1; log 'R153-ABORT dirty source'; exit 1; }
log "R153-START iso=$START_ISO epoch=$START_EPOCH cap_s=$CAP_S reps=$REPS wheel_md5=$EXPECTED_MD5 source_head=$EXPECTED_HEAD"
run_arm() {
  name=$1
  flag_value=$2
  gen_tokens=$3
  mode=$4
  remaining=$((CAP_S - ($(date +%s) - START_EPOCH)))
  if [ "$remaining" -le 0 ]; then FAILED=1; log "R153-ARM-DONE arm=$name rc=124 cap_stop=true"; return 124; fi
  if [ "$flag_value" = 1 ]; then flag_env='env MLX_ROCM_QMM_FUSED_UNPACK=1'; else flag_env='env -u MLX_ROCM_QMM_FUSED_UNPACK'; fi
  raw="$OUT/raw/$name"
  trace="$OUT/traces/$name"
  mkdir -p "$raw" "$trace"
  logfile="$OUT/logs/$name.log"
  cmd=("$PY" "$PROBE" phi4-mini "$MODEL" "$raw" unprofiled)
  if [ "$mode" = profiled ]; then
    cmd=("$PROFILER" --kernel-trace true --output-format csv --output-directory "$trace" -- "${cmd[@]}")
  fi
  printf 'arm=%s flag=%s gen_tokens=%s mode=%s command=' "$name" "$flag_value" "$gen_tokens" "$mode" >>"$OUT/command.txt"
  printf '%q ' "${cmd[@]}" >>"$OUT/command.txt"
  printf '\n' >>"$OUT/command.txt"
  log "R153-ARM-START arm=$name flag=$flag_value gen_tokens=$gen_tokens mode=$mode timeout_s=$remaining reps=$REPS"
  (cd "$W" && $flag_env PYTHONPATH="$PYROOT:$DEPS" R70_REPO="$W" R70_EXPECTED_SO_MD5="$EXPECTED_MD5" R70_BINARY_SOURCE="R153_${name}" R70_REQUIRE_RESIDENCY=1 R70_REPS="$REPS" R70_GEN_TOKENS="$gen_tokens" R70_OUTPUT_GATE=1 R141_PROMPT_JSON="$PROMPT" MLX_ROCM_QMM_PATH_TRACE=1 timeout "$remaining" "${cmd[@]}") >"$logfile" 2>&1
  rc=$?
  printf '%s\n' "$rc" >"$OUT/results/$name.rc"
  if [ -f "$raw/phi4-mini-unprofiled.json" ]; then cp "$raw/phi4-mini-unprofiled.json" "$OUT/results/$name.json"; fi
  log "R153-ARM-DONE arm=$name flag=$flag_value gen_tokens=$gen_tokens mode=$mode iso=$(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$rc"
  if [ "$rc" -ne 0 ]; then FAILED=1; return "$rc"; fi
  return 0
}
run_arm control-prefill 0 1 profiled || FAILED=1
run_arm candidate-prefill 1 1 profiled || FAILED=1
run_arm control-both 0 512 unprofiled || FAILED=1
run_arm candidate-both 1 512 unprofiled || FAILED=1
exit "$FAILED"
