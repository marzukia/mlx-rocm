#!/bin/bash
set -u
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export TMPDIR=/var/tmp
A=${R150B_ARTIFACT_DIR:-$HOME/r150b-attempt1}
W=${R150B_SOURCE_DIR:-$HOME/r144-window}
OUT=${R150B_OUT:-$HOME/r150b-attention}
PYROOT=$A/venv/lib/python3.14/site-packages
DEPS=$A/deps
PY=$A/venv/bin/python
MD5=$(cat "$A/wheel.so.md5")
EXPECTED_MD5=79cca85acd41e3d489c059055713714f
EXPECTED_HEAD=44a081276153432ed9e6d562363318114b9f998f
PROFILER=${R150B_PROFILER:-/mnt/"models"/radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3}
MODEL=${R150B_MODEL:-$HOME/models/Phi-4-mini-instruct-q8full}
PROMPT=${R150B_PROMPT_JSON:-$OUT/phi4-prompt.json}
CAP_S=${R150B_CAP_S:-120}
mkdir -p "$OUT/raw" "$OUT/logs" "$OUT/results" "$OUT/traces"
if [ -e "$OUT/session.env" ]; then
  printf '%s\n' 'R150B-ABORT prior session output present' | tee "$OUT/logs/abort.log"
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
  elapsed=$((done_epoch - START_EPOCH))
  {
    printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\n' "$START_ISO" "$START_EPOCH" "$done_iso" "$done_epoch"
    printf 'elapsed_s=%s\nfailed=%s\nrc=%s\nwheel_md5=%s\nprofiler_md5=%s\nbuild=false\nproduct_change=NONE\ngpu_used=true\n' "$elapsed" "$FAILED" "$rc" "$MD5" "$PROFILER_MD5"
  } >"$OUT/session.env"
  log "R150B-SESSION-DONE iso=$done_iso epoch=$done_epoch elapsed_s=$elapsed failed=$FAILED rc=$rc"
}
trap finish EXIT
log "R150B-START iso=$START_ISO epoch=$START_EPOCH cap_s=$CAP_S wheel_md5=$MD5 source_head=$EXPECTED_HEAD price=two_profiled_runs_no_build"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PYROOT:$DEPS" R116_EXPECTED_SO_MD5="$MD5" ROCR_VISIBLE_DEVICES=0
ulimit -c 0
exec 9>>$HOME/gpu.lock.1
if ! flock -n 9; then FAILED=1; log 'R150B-ABORT gpu.lock.1 held'; exit 1; fi
printf 'r149-attention\n' >&9
PROFILER_MD5=$(md5sum "$PROFILER" | cut -d' ' -f1)
for path in "$PY" "$PROFILER" "$PYROOT/mlx/lib/libmlx.so" "$MODEL" "$PROMPT" "$SCRIPT_DIR/r70_probe.py"; do
  [ -e "$path" ] || { FAILED=1; log "R150B-ABORT missing=$path"; exit 1; }
done
[ "$MD5" = "$EXPECTED_MD5" ] || { FAILED=1; log "R150B-ABORT wheel_file_mismatch=$MD5"; exit 1; }
actual_md5=$(md5sum "$PYROOT/mlx/lib/libmlx.so" | cut -d' ' -f1)
[ "$actual_md5" = "$EXPECTED_MD5" ] || { FAILED=1; log "R150B-ABORT wheel_mismatch=$actual_md5"; exit 1; }
actual_head=$(git -C "$W" rev-parse HEAD)
[ "$actual_head" = "$EXPECTED_HEAD" ] || { FAILED=1; log "R150B-ABORT source_head_mismatch=$actual_head"; exit 1; }
[ -z "$(git -C "$W" status --porcelain)" ] || { FAILED=1; log 'R150B-ABORT dirty source'; exit 1; }
log "R150B-PROVENANCE wheel_md5=$MD5 profiler_md5=$PROFILER_MD5 prompt=$PROMPT model=$MODEL"
run_arm() {
  flag_value=$1
  name=$2
  remaining=$((CAP_S - ($(date +%s) - START_EPOCH)))
  if [ "$remaining" -le 0 ]; then FAILED=1; log "R150B-ARM-DONE arm=$name rc=124 cap_stop=true"; return 124; fi
  if [ "$flag_value" = 1 ]; then flag_env='env MLX_ROCM_RETILE_ATTENTION=1'; else flag_env='env -u MLX_ROCM_RETILE_ATTENTION'; fi
  trace="$OUT/traces/$name"
  raw="$OUT/raw/$name"
  mkdir -p "$trace" "$raw"
  logfile="$OUT/logs/$name.log"
  cmd=("$PROFILER" --kernel-trace true --output-format csv --output-directory "$trace" -- "$PY" "$SCRIPT_DIR/r70_probe.py" phi4-mini "$MODEL" "$raw" unprofiled)
  printf 'arm=%s flag=%s command=' "$name" "$flag_value" >>"$OUT/command.txt"
  printf '%q ' "${cmd[@]}" >>"$OUT/command.txt"
  printf '\n' >>"$OUT/command.txt"
  log "R150B-ARM-START arm=$name flag=$flag_value iso=$(date -u +%Y-%m-%dT%H:%M:%SZ) timeout_s=$remaining reps=10 cold_excluded=1"
  (cd "$W" && $flag_env PYTHONPATH="$PYROOT:$DEPS" R70_REPO="$W" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE="R150B_${name}" R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=0 R141_PROMPT_JSON="$PROMPT" MLX_ROCM_QMM_PATH_TRACE=1 FA_PROFILE=1 timeout "$remaining" "${cmd[@]}") >"$logfile" 2>&1
  rc=$?
  printf '%s\n' "$rc" >"$OUT/results/$name.rc"
  if [ -f "$raw/phi4-mini-unprofiled.json" ]; then cp "$raw/phi4-mini-unprofiled.json" "$OUT/results/$name.json"; fi
  faphase_count=$(grep -c 'FAPHASE' "$logfile" 2>/dev/null || true)
  log "R150B-ARM-DONE arm=$name flag=$flag_value iso=$(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$rc faphase_lines=$faphase_count"
  if [ "$rc" -ne 0 ]; then FAILED=1; return "$rc"; fi
  return 0
}
run_arm 0 shipped || FAILED=1
run_arm 1 candidate || FAILED=1
exit "$FAILED"
