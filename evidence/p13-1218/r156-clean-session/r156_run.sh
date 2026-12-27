#!/bin/bash
set -u
ROOT=${R156_ROOT:-__HOME__/r156-clean-session}
REPO=__HOME__/r138-retile
PROFILER=__GUEST_MODELS__/radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3
MD5=e91103079fb250d037b8374f313ea9e0
HEAD=890a863b55f08405fe02c1dbb5d37ad337d7edf6
CAP_S=${1:-150}
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
unset PYTHONPATH MLX_SDPA_NO_WMMA FA_PROFILE R140_PROMPT_JSON R141_PROMPT_JSON
ulimit -c 0
mkdir -p "$ROOT/raw" "$ROOT/logs" "$ROOT/results" "$ROOT/traces"
ln -sfn __HOME__/r138-attempt1/venv "$ROOT/venv"
ln -sfn __HOME__/r138-attempt1/deps "$ROOT/deps"
PYROOT=$ROOT/venv/lib/python3.14/site-packages
DEPS=$ROOT/deps
PY=$ROOT/venv/bin/python
PROBE=$ROOT/r70_probe.py
ANALYZE=$ROOT/r156_analyze.py
log() { printf '%s\n' "$*" | tee -a "$ROOT/session.log"; }
START_EPOCH=$(date +%s)
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
FAILED=0
finish() {
  rc=$?
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  done_epoch=$(date +%s)
  {
    printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\n' "$START_ISO" "$START_EPOCH" "$done_iso" "$done_epoch"
    printf 'elapsed_s=%s\nfailed=%s\nrc=%s\nwheel_md5=%s\nbuild=false\ngpu_used=true\n' "$((done_epoch-START_EPOCH))" "$FAILED" "$rc" "$MD5"
  } >"$ROOT/session.env"
  printf 'R156-RUN-DONE iso=%s epoch=%s elapsed_s=%s failed=%s rc=%s\n' "$done_iso" "$done_epoch" "$((done_epoch-START_EPOCH))" "$FAILED" "$rc" | tee -a "$ROOT/session.log"
}
trap finish EXIT
for path in "$PY" "$PROBE" "$ANALYZE" "$PROFILER" "$PYROOT/mlx/lib/libmlx.so"; do
  [ -e "$path" ] || { log "R156-RUN-ABORT missing=$path"; exit 1; }
done
[ "$(md5sum "$PYROOT/mlx/lib/libmlx.so" | cut -d' ' -f1)" = "$MD5" ] || { log 'R156-RUN-ABORT wheel_mismatch'; exit 1; }
[ "$(git -C "$REPO" rev-parse HEAD)" = "$HEAD" ] || { log 'R156-RUN-ABORT repo_head_mismatch'; exit 1; }
[ -z "$(git -C "$REPO" status --porcelain)" ] || { log 'R156-RUN-ABORT repo_not_clean'; exit 1; }
exec 9>>__HOME__/gpu.lock.1
if ! flock -n 9; then log 'R156-RUN-ABORT gpu_lock_held'; exit 4; fi
printf '%s\n' 'r156-clean-session' >&9
log "R156-RUN-START iso=$START_ISO epoch=$START_EPOCH cap_s=$CAP_S wheel_md5=$MD5 head=$HEAD"
log "R156-PROFILER path=$PROFILER md5=$(md5sum "$PROFILER" | cut -d' ' -f1)"
"$PROFILER" --version 2>&1 | head -3 | tee -a "$ROOT/session.log"
run_arm() {
  run_name=$1
  mode=$2
  face=$3
  model=$4
  prompt=$5
  prefix=$6
  remaining=$((CAP_S - ($(date +%s) - START_EPOCH)))
  if [ "$remaining" -le 0 ]; then log "R156-CAP-STOP run=$run_name"; return 124; fi
  out="$ROOT/raw/$run_name"
  trace="$ROOT/traces/$run_name"
  logfile="$ROOT/logs/$run_name.log"
  if [ -d "$out" ] && [ -n "$(find "$out" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
    log "R156-ARM-ABORT output_dir_nonempty dir=$out"
    return 2
  fi
  mkdir -p "$out" "$trace"
  log "R156-ARM-OUTPUT dir=$out"
  log "R156-ARM-START run=$run_name mode=$mode timeout_s=$remaining reps=10 cold_excluded=1 wheel_md5=$MD5 prompt_json=$prompt"
  if [ "$mode" = profiled ]; then
    (
      cd "$REPO" || exit 1
      env MLX_ROCM_RETILE_ATTENTION=0 PYTHONPATH="$PYROOT:$DEPS" R89_PYROOT="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE="R156_${run_name}" R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=1 MLX_ROCM_QMM_PATH_TRACE=1 R140_PROMPT_JSON="$prompt" R141_PROMPT_JSON="$prompt" \
        timeout "$remaining" "$PROFILER" --kernel-trace -d "$trace" -f csv -- "$PY" "$PROBE" "$face" "$model" "$out" unprofiled
    ) >"$logfile" 2>&1
  else
    (
      cd "$REPO" || exit 1
      env MLX_ROCM_RETILE_ATTENTION=0 PYTHONPATH="$PYROOT:$DEPS" R89_PYROOT="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE="R156_${run_name}" R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=1 MLX_ROCM_QMM_PATH_TRACE=1 R140_PROMPT_JSON="$prompt" R141_PROMPT_JSON="$prompt" \
        timeout "$remaining" "$PY" "$PROBE" "$face" "$model" "$out" unprofiled
    ) >"$logfile" 2>&1
  fi
  rc=$?
  printf '%s\n' "$rc" >"$ROOT/results/$run_name.rc"
  if [ -f "$out/$face-unprofiled.json" ]; then cp "$out/$face-unprofiled.json" "$ROOT/results/$run_name.json"; fi
  log "R156-ARM-DONE run=$run_name mode=$mode rc=$rc"
  if [ "$rc" -ne 0 ]; then FAILED=1; fi
  return "$rc"
}
run_face() {
  face=$1
  model=$2
  prompt=$3
  prefix=$4
  layers=$5
  [ -e "$model" ] || { log "R156-RUN-ABORT missing_model=$model"; exit 1; }
  [ -e "$prompt" ] || { log "R156-RUN-ABORT missing_prompt=$prompt"; exit 1; }
  face_root="$ROOT/$prefix"
  if [ -d "$face_root" ] && [ -n "$(find "$face_root" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
    log "R156-FACE-ABORT output_dir_nonempty dir=$face_root"
    exit 2
  fi
  mkdir -p "$face_root"
  log "R156-FACE-OUTPUT dir=$face_root"
  run_arm "$prefix-unprofiled" unprofiled "$face" "$model" "$prompt" "$prefix" || exit $?
  run_arm "$prefix-profiled" profiled "$face" "$model" "$prompt" "$prefix" || exit $?
  ln -sfn "$ROOT/results" "$face_root/results"
  ln -sfn "$ROOT/traces" "$face_root/traces"
  "$PY" "$ANALYZE" "$face_root" "$face" "$prefix-unprofiled" "$prefix-profiled" "$MD5" "$layers" >"$ROOT/logs/$prefix-analyze.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ]; then FAILED=1; exit "$rc"; fi
}
run_face phi4-mini __HOME__/models/Phi-4-mini-instruct-q8full __HOME__/r141-phi4-attempt3/phi4-prompt.json r156-phi4 32
run_face llama32-3b __HOME__/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e __HOME__/r140-llama32-attempt1/llama32-prompt.json r156-llama32 28
exit 0
