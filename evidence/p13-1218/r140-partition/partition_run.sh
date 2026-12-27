#!/bin/bash
set -u
FACE=$1
PREFIX=$2
MODEL=$3
PROMPT_JSON=$4
CAP_S=${5:-180}
A=${R140_ARTIFACT_DIR:-$HOME/r140-partition}
REPO=$HOME/r138-retile
PYROOT=$A/venv/lib/python3.14/site-packages
DEPS=$A/deps
PY=$A/venv/bin/python
PROBE=$A/r70_probe.py
ANALYZE=$A/partition_analyze.py
PROFILER=<GUEST_MODELS>/radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3
MD5=e91103079fb250d037b8374f313ea9e0
HEAD=890a863b55f08405fe02c1dbb5d37ad337d7edf6
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
unset PYTHONPATH MLX_SDPA_NO_WMMA FA_PROFILE R140_PROMPT_JSON R141_PROMPT_JSON
ulimit -c 0
mkdir -p "$A/raw" "$A/logs" "$A/results" "$A/traces"
ln -sfn "$HOME/r138-attempt1/venv" "$A/venv"
ln -sfn "$HOME/r138-attempt1/deps" "$A/deps"
log() { printf '%s\n' "$*" | tee -a "$A/session.log"; }
START_EPOCH=$(date +%s)
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
FAILED=0
finish() {
  rc=$?
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  done_epoch=$(date +%s)
  {
    printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\n' "$START_ISO" "$START_EPOCH" "$done_iso" "$done_epoch"
    printf 'elapsed_s=%s\nfailed=%s\nrc=%s\nwheel_md5=%s\nface=%s\nbuild=false\ngpu_used=true\n' "$((done_epoch-START_EPOCH))" "$FAILED" "$rc" "$MD5" "$FACE"
  } >"$A/session.env"
  printf 'R140-RUN-DONE iso=%s epoch=%s elapsed_s=%s failed=%s rc=%s\n' "$done_iso" "$done_epoch" "$((done_epoch-START_EPOCH))" "$FAILED" "$rc" | tee -a "$A/session.log"
}
trap finish EXIT
for path in "$PY" "$PROBE" "$ANALYZE" "$PROFILER" "$MODEL" "$PROMPT_JSON" "$PYROOT/mlx/lib/libmlx.so"; do
  [ -e "$path" ] || { log "R140-RUN-ABORT missing=$path"; exit 1; }
done
[ "$(md5sum "$PYROOT/mlx/lib/libmlx.so" | cut -d' ' -f1)" = "$MD5" ] || { log 'R140-RUN-ABORT wheel_mismatch'; exit 1; }
[ "$(git -C "$REPO" rev-parse HEAD)" = "$HEAD" ] || { log 'R140-RUN-ABORT repo_head_mismatch'; exit 1; }
[ -z "$(git -C "$REPO" status --porcelain)" ] || { log 'R140-RUN-ABORT repo_not_clean'; exit 1; }
exec 9>$HOME/gpu.lock.1
if ! flock -n 9; then log 'R140-RUN-ABORT gpu_lock_held'; exit 4; fi
printf '%s\n' "$PREFIX" >&9
log "R140-RUN-START iso=$START_ISO epoch=$START_EPOCH face=$FACE prefix=$PREFIX cap_s=$CAP_S wheel_md5=$MD5"
log "R140-PROFILER path=$PROFILER md5=$(md5sum "$PROFILER" | cut -d' ' -f1)"
"$PROFILER" --version 2>&1 | head -3 | tee -a "$A/session.log"
run_arm() {
  run_name=$1
  flag_value=$2
  mode=$3
  remaining=$((CAP_S - ($(date +%s) - START_EPOCH)))
  if [ "$remaining" -le 0 ]; then log "R140-CAP-STOP run=$run_name"; return 124; fi
  out="$A/raw/$run_name"
  trace="$A/traces/$run_name"
  logfile="$A/logs/$run_name.log"
  mkdir -p "$out" "$trace"
  flag_env="env MLX_ROCM_RETILE_ATTENTION=$flag_value"
  log "R140-ARM-START run=$run_name flag_value=$flag_value mode=$mode timeout_s=$remaining reps=10 cold_excluded=1 wheel_md5=$MD5 prompt_json=$PROMPT_JSON"
  if [ "$mode" = profiled ]; then
    (
      cd "$REPO" || exit 1
      $flag_env PYTHONPATH="$PYROOT:$DEPS" R89_PYROOT="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE="R140_${run_name}" R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=1 MLX_ROCM_QMM_PATH_TRACE=1 R140_PROMPT_JSON="$PROMPT_JSON" R141_PROMPT_JSON="$PROMPT_JSON" \
        timeout "$remaining" "$PROFILER" --kernel-trace -d "$trace" -f csv -- "$PY" "$PROBE" "$FACE" "$MODEL" "$out" unprofiled
    ) >"$logfile" 2>&1
  else
    (
      cd "$REPO" || exit 1
      $flag_env PYTHONPATH="$PYROOT:$DEPS" R89_PYROOT="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE="R140_${run_name}" R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=1 MLX_ROCM_QMM_PATH_TRACE=1 R140_PROMPT_JSON="$PROMPT_JSON" R141_PROMPT_JSON="$PROMPT_JSON" \
        timeout "$remaining" "$PY" "$PROBE" "$FACE" "$MODEL" "$out" unprofiled
    ) >"$logfile" 2>&1
  fi
  rc=$?
  printf '%s\n' "$rc" >"$A/results/$run_name.rc"
  if [ -f "$out/$FACE-unprofiled.json" ]; then cp "$out/$FACE-unprofiled.json" "$A/results/$run_name.json"; fi
  log "R140-ARM-DONE run=$run_name flag_value=$flag_value mode=$mode rc=$rc"
  if [ "$rc" -ne 0 ]; then FAILED=1; fi
  return "$rc"
}
run_arm "$PREFIX-control-unprofiled" 0 unprofiled || exit $?
run_arm "$PREFIX-control-profiled" 0 profiled || exit $?
run_arm "$PREFIX-candidate-unprofiled" 1 unprofiled || exit $?
run_arm "$PREFIX-candidate-profiled" 1 profiled || exit $?
"$PY" "$ANALYZE" "$A" "$FACE" "$PREFIX-control-unprofiled" "$PREFIX-control-profiled" "$PREFIX-candidate-unprofiled" "$PREFIX-candidate-profiled" "$MD5" >"$A/analyze.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then FAILED=1; fi
exit "$rc"
