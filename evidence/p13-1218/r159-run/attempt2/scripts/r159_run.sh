#!/bin/bash
set -u
ROOT=${R159_ROOT:-$HOME/r159-run}
REPO=${R159_REPO:-$HOME/r159-window}
VENV=${R159_VENV:-$HOME/r159-attempt2/venv}
DEPS=${R159_DEPS:-$HOME/r159-attempt2/deps}
PROFILER=${R159_PROFILER:-<GUEST_MODELS>/radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3}
MD5=ede5192c6c827d3df51bf70b3ec4537b
HEAD=ba7c28dfcd769a49b804f5d7c5306606d000cd55
CAP_S=${R159_CAP_S:-300}
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
unset PYTHONPATH MLX_SDPA_NO_WMMA FA_PROFILE R140_PROMPT_JSON R141_PROMPT_JSON MLX_ROCM_R159 MLX_ROCM_RETILE_ATTENTION
ulimit -c 0
mkdir -p "$ROOT/raw" "$ROOT/logs" "$ROOT/results" "$ROOT/traces"
if [ -e "$ROOT/session.env" ]; then
  printf '%s\n' 'R159-ABORT prior session output present' | tee "$ROOT/logs/abort.log"
  exit 2
fi
START_EPOCH=$(date +%s)
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
FAILED=0
log() { printf '%s\n' "$*" | tee -a "$ROOT/session.log"; }
finish() {
  rc=$?
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  done_epoch=$(date +%s)
  {
    printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\n' "$START_ISO" "$START_EPOCH" "$done_iso" "$done_epoch"
    printf 'elapsed_s=%s\nfailed=%s\nrc=%s\nwheel_md5=%s\nsource_head=%s\nbuild=true\ngpu_used=true\n' "$((done_epoch-START_EPOCH))" "$FAILED" "$rc" "$MD5" "$HEAD"
  } >"$ROOT/session.env"
  log "R159-RUN-DONE iso=$done_iso epoch=$done_epoch elapsed_s=$((done_epoch-START_EPOCH)) failed=$FAILED rc=$rc"
}
trap finish EXIT
PYROOT=$VENV/lib/python3.14/site-packages
PY=$VENV/bin/python
PROBE=$ROOT/scripts/r70_probe.py
ANALYZE=$ROOT/scripts/r156_analyze.py
GATE1=$ROOT/scripts/r159_gate1.py
COMPARE=$ROOT/scripts/r159_compare.py
for path in "$PY" "$PROBE" "$ANALYZE" "$GATE1" "$COMPARE" "$PROFILER" "$PYROOT/mlx/lib/libmlx.so"; do
  [ -e "$path" ] || { log "R159-ABORT missing=$path"; exit 1; }
done
[ "$(md5sum "$PYROOT/mlx/lib/libmlx.so" | cut -d' ' -f1)" = "$MD5" ] || { log 'R159-ABORT wheel_mismatch'; exit 1; }
[ "$(git -C "$REPO" rev-parse HEAD)" = "$HEAD" ] || { log 'R159-ABORT repo_head_mismatch'; exit 1; }
[ -z "$(git -C "$REPO" status --porcelain)" ] || { log 'R159-ABORT repo_not_clean'; exit 1; }
exec 9>>$HOME/gpu.lock.1
if ! flock -n 9; then log 'R159-ABORT gpu_lock_held'; exit 4; fi
printf '%s\n' 'r159-paired-arms' >&9
log "R159-RUN-START iso=$START_ISO epoch=$START_EPOCH cap_s=$CAP_S wheel_md5=$MD5 head=$HEAD"
log "R159-PROFILER path=$PROFILER md5=$(md5sum "$PROFILER" | cut -d' ' -f1)"
run_arm() {
  run_name=$1
  mode=$2
  face=$3
  model=$4
  prompt=$5
  flag_value=$6
  remaining=$((CAP_S - ($(date +%s) - START_EPOCH)))
  if [ "$remaining" -le 0 ]; then log "R159-CAP-STOP run=$run_name"; return 124; fi
  out="$ROOT/raw/$run_name"
  trace="$ROOT/traces/$run_name"
  logfile="$ROOT/logs/$run_name.log"
  if [ -d "$out" ] && [ -n "$(find "$out" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
    log "R159-ARM-ABORT output_dir_nonempty dir=$out"
    return 2
  fi
  mkdir -p "$out" "$trace"
  log "R159-ARM-OUTPUT dir=$out"
  log "R159-ARM-START run=$run_name mode=$mode flag=$flag_value timeout_s=$remaining reps=10 cold_excluded=1 wheel_md5=$MD5 prompt_json=$prompt"
  log "R159-FORM run=$run_name form=identity_run_gen_tokens_1 label=prefill+1 decode step"
  if [ "$mode" = profiled ]; then
    (
      cd "$REPO" || exit 1
      env MLX_ROCM_RETILE_ATTENTION=0 MLX_ROCM_R159="$flag_value" PYTHONPATH="$PYROOT:$DEPS" R89_PYROOT="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE="R159_${run_name}" R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=1 MLX_ROCM_QMM_PATH_TRACE=1 R140_PROMPT_JSON="$prompt" R141_PROMPT_JSON="$prompt" \
        timeout "$remaining" "$PROFILER" --kernel-trace -d "$trace" -f csv -- "$PY" "$PROBE" "$face" "$model" "$out" unprofiled
    ) >"$logfile" 2>&1
  else
    (
      cd "$REPO" || exit 1
      env MLX_ROCM_RETILE_ATTENTION=0 MLX_ROCM_R159="$flag_value" PYTHONPATH="$PYROOT:$DEPS" R89_PYROOT="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE="R159_${run_name}" R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=1 MLX_ROCM_QMM_PATH_TRACE=1 R140_PROMPT_JSON="$prompt" R141_PROMPT_JSON="$prompt" \
        timeout "$remaining" "$PY" "$PROBE" "$face" "$model" "$out" unprofiled
    ) >"$logfile" 2>&1
  fi
  rc=$?
  printf '%s\n' "$rc" >"$ROOT/results/$run_name.rc"
  if [ -f "$out/$face-unprofiled.json" ]; then cp "$out/$face-unprofiled.json" "$ROOT/results/$run_name.json"; fi
  log "R159-ARM-DONE run=$run_name mode=$mode flag=$flag_value iso=$(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$rc"
  return "$rc"
}
analyze_arm() {
  prefix=$1
  arm=$2
  face=$3
  layers=$4
  face_root="$ROOT/$prefix-$arm"
  mkdir -p "$face_root"
  ln -sfn "$ROOT/results" "$face_root/results"
  ln -sfn "$ROOT/traces" "$face_root/traces"
  "$PY" "$ANALYZE" "$face_root" "$face" "$prefix-$arm-unprofiled" "$prefix-$arm-profiled" "$MD5" "$layers" >"$ROOT/logs/$prefix-$arm-analyze.log" 2>&1
  rc=$?
  cat "$ROOT/logs/$prefix-$arm-analyze.log" | tee -a "$ROOT/session.log"
  return "$rc"
}
run_face() {
  prefix=$1
  face=$2
  model=$3
  prompt=$4
  layers=$5
  phi4_gate=$6
  [ -e "$model" ] || { log "R159-ABORT missing_model=$model"; exit 1; }
  [ -e "$prompt" ] || { log "R159-ABORT missing_prompt=$prompt"; exit 1; }
  run_arm "$prefix-control-unprofiled" unprofiled "$face" "$model" "$prompt" 0 || exit $?
  run_arm "$prefix-control-profiled" profiled "$face" "$model" "$prompt" 0 || exit $?
  run_arm "$prefix-candidate-unprofiled" unprofiled "$face" "$model" "$prompt" 1 || exit $?
  run_arm "$prefix-candidate-profiled" profiled "$face" "$model" "$prompt" 1 || exit $?
  "$PY" "$GATE1" "$ROOT/logs/$prefix-candidate-profiled.log" "$ROOT/traces/$prefix-candidate-profiled" "$ROOT/$prefix-gate1.json" >"$ROOT/logs/$prefix-gate1.log" 2>&1
  rc=$?
  cat "$ROOT/logs/$prefix-gate1.log" | tee -a "$ROOT/session.log"
  if [ "$rc" -ne 0 ]; then FAILED=1; exit "$rc"; fi
  analyze_arm "$prefix" control "$face" "$layers" || exit $?
  analyze_arm "$prefix" candidate "$face" "$layers" || exit $?
  "$PY" "$COMPARE" "$ROOT" "$face" "$prefix" "$MD5" "$HEAD" "$layers" "$phi4_gate" >"$ROOT/logs/$prefix-compare.log" 2>&1
  rc=$?
  cat "$ROOT/logs/$prefix-compare.log" | tee -a "$ROOT/session.log"
  if [ "$rc" -ne 0 ]; then FAILED=1; exit "$rc"; fi
}
run_face phi4 phi4-mini "$HOME/models/Phi-4-mini-instruct-q8full" "$HOME/r141-phi4-attempt3/phi4-prompt.json" 32 1
run_face llama32 llama32-3b "$HOME/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e" "$HOME/r140-llama32-attempt1/llama32-prompt.json" 28 0
exit "$FAILED"
