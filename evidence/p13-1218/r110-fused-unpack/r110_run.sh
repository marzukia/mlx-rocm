#!/bin/bash
set -u
A="${R110_ATTEMPT_DIR:-/home/andryo/r110-attempt1}"
CONTROL_REPO="${R110_CONTROL_REPO:-/home/andryo/r94-candidate}"
CANDIDATE_REPO="${R110_CANDIDATE_REPO:-/home/andryo/r110-fused-unpack}"
CONTROL_PYROOT="${R110_CONTROL_PYROOT:-/home/andryo/r94-venv/lib/python3.14/site-packages}"
CANDIDATE_PYROOT="${R110_CANDIDATE_PYROOT:-/home/andryo/r110-venv/lib/python3.14/site-packages}"
PY="${R110_PYTHON:-/home/andryo/r62-attempt1/venv/bin/python}"
PROBE="${R110_PROBE:-/home/andryo/r87-attempt1/r70_probe.py}"
PROFILER="${R110_PROFILER:-/home/andryo/r94-rocm/core-7.14/bin/rocprofv3}"
MODEL="${R110_MODEL:-/home/andryo/models/Phi-4-mini-instruct-q8full}"
CONTROL_MD5=23039c8fa8777db8ec83763fef442fc0
CONTROL_HEAD=d4428f7d9473a36ad9015d6aa018ed0bcfb541ca
CANDIDATE_HEAD=$(cat "$A/candidate.head")
CANDIDATE_MD5=$(cat "$A/wheel.so.md5")
CAP_S="${R110_RUN_CAP_S:-90}"
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
unset PYTHONPATH MLX_SDPA_NO_WMMA FA_PROFILE MLX_ROCM_LAYOUT_FUSED_STAGING MLX_ROCM_WMMA_QMM MLX_ROCM_QMM_FUSED_UNPACK
ulimit -c 0
mkdir -p "$A/raw" "$A/logs" "$A/results"
log() { printf '%s\n' "$*" | tee -a "$A/session.log"; }
fail() { log "R110-ABORT $*"; exit 1; }
for path in "$PY" "$PROBE" "$PROFILER" "$MODEL" "$CONTROL_PYROOT/mlx/lib/libmlx.so" "$CANDIDATE_PYROOT/mlx/lib/libmlx.so"; do
  [ -e "$path" ] || fail "missing $path"
done
[ "$(git -C "$CONTROL_REPO" rev-parse HEAD)" = "$CONTROL_HEAD" ] || fail 'control head mismatch'
[ "$(git -C "$CANDIDATE_REPO" rev-parse HEAD)" = "$CANDIDATE_HEAD" ] || fail 'candidate head mismatch'
[ -z "$(git -C "$CONTROL_REPO" status --porcelain)" ] || fail 'control worktree not clean'
[ -z "$(git -C "$CANDIDATE_REPO" status --porcelain)" ] || fail 'candidate worktree not clean'
[ "$(md5sum "$CONTROL_PYROOT/mlx/lib/libmlx.so" | cut -d' ' -f1)" = "$CONTROL_MD5" ] || fail 'control wheel mismatch'
[ "$(md5sum "$CANDIDATE_PYROOT/mlx/lib/libmlx.so" | cut -d' ' -f1)" = "$CANDIDATE_MD5" ] || fail 'candidate wheel mismatch'
PROFILER_MD5=$(md5sum "$PROFILER" | cut -d' ' -f1)
log "R110-PREFLIGHT profiler_md5=$PROFILER_MD5 control_head=$CONTROL_HEAD candidate_head=$CANDIDATE_HEAD candidate_md5=$CANDIDATE_MD5"
exec 9>/home/andryo/gpu.lock.1
if ! flock -n 9; then fail 'gpu.lock.1 held by another job'; fi
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
START_EPOCH=$(date +%s)
FAILED=0
write_env() {
  local done_iso done_epoch elapsed
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  done_epoch=$(date +%s)
  elapsed=$((done_epoch - START_EPOCH))
  { printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\n' "$START_ISO" "$START_EPOCH" "$done_iso" "$done_epoch"; printf 'elapsed_s=%s\ncap_s=%s\nfailed=%s\n' "$elapsed" "$CAP_S" "$FAILED"; } >"$A/session.env"
}
finish() { write_env; log "R110-SESSION-DONE iso=$(date -u +%Y-%m-%dT%H:%M:%SZ) failed=$FAILED"; }
trap finish EXIT
log "R110-SESSION-START iso=$START_ISO epoch=$START_EPOCH cap_s=$CAP_S arms=control-unprofiled,candidate-unprofiled,control-profiled,candidate-profiled reps=10 cold_excluded=1"
run_arm() {
  local run_name=$1 arm=$2 repo=$3 pyroot=$4 expected_md5=$5 mode=$6
  local remaining out trace start_iso start_epoch rc done_iso done_epoch elapsed flag_env
  remaining=$((CAP_S - ($(date +%s) - START_EPOCH)))
  if [ "$remaining" -le 0 ]; then FAILED=1; log "R110-CAP-STOP run=$run_name"; return 124; fi
  out="$A/raw/$run_name"
  trace="$A/trace-$run_name"
  mkdir -p "$out" "$trace"
  start_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  start_epoch=$(date +%s)
  flag_env="env -u MLX_ROCM_QMM_FUSED_UNPACK"
  if [ "$arm" = candidate ]; then flag_env='env MLX_ROCM_QMM_FUSED_UNPACK=1'; fi
  log "R110-ARM-START run=$run_name arm=$arm mode=$mode iso=$start_iso epoch=$start_epoch timeout_s=$remaining reps=10 wheel_md5=$expected_md5 flag=$flag_env"
  if [ "$mode" = profiled ]; then
    (
      cd "$repo" || exit 1
      $flag_env PYTHONPATH="$pyroot" R89_PYROOT="$pyroot" R70_REPO="$repo" R70_EXPECTED_SO_MD5="$expected_md5" R70_BINARY_SOURCE="R110_${run_name}" R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=1 MLX_COUNT_COPIES=1 MLX_ROCM_QMM_PATH_TRACE=1 \
        timeout "$remaining" "$PROFILER" --kernel-trace -d "$trace" -f csv -- "$PY" "$PROBE" phi4-mini "$MODEL" "$out" unprofiled
    ) >"$A/logs/$run_name.log" 2>&1
  else
    (
      cd "$repo" || exit 1
      $flag_env PYTHONPATH="$pyroot" R89_PYROOT="$pyroot" R70_REPO="$repo" R70_EXPECTED_SO_MD5="$expected_md5" R70_BINARY_SOURCE="R110_${run_name}" R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=1 MLX_ROCM_QMM_PATH_TRACE=1 \
        timeout "$remaining" "$PY" "$PROBE" phi4-mini "$MODEL" "$out" unprofiled
    ) >"$A/logs/$run_name.log" 2>&1
  fi
  rc=$?
  printf '%s\n' "$rc" >"$A/results/$run_name.rc"
  if [ -f "$out/phi4-mini-unprofiled.json" ]; then cp "$out/phi4-mini-unprofiled.json" "$A/results/$run_name.json"; fi
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  done_epoch=$(date +%s)
  elapsed=$((done_epoch - start_epoch))
  { printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\nelapsed_s=%s\nrc=%s\n' "$start_iso" "$start_epoch" "$done_iso" "$done_epoch" "$elapsed" "$rc"; } >"$A/results/$run_name.env"
  log "R110-ARM-DONE run=$run_name arm=$arm mode=$mode iso=$done_iso epoch=$done_epoch elapsed_s=$elapsed rc=$rc"
  if [ "$rc" -ne 0 ]; then FAILED=1; return "$rc"; fi
  return 0
}
run_arm control-unprofiled control "$CONTROL_REPO" "$CONTROL_PYROOT" "$CONTROL_MD5" unprofiled || exit $?
run_arm candidate-unprofiled candidate "$CANDIDATE_REPO" "$CANDIDATE_PYROOT" "$CANDIDATE_MD5" unprofiled || exit $?
run_arm control-profiled control "$CONTROL_REPO" "$CONTROL_PYROOT" "$CONTROL_MD5" profiled || exit $?
run_arm candidate-profiled candidate "$CANDIDATE_REPO" "$CANDIDATE_PYROOT" "$CANDIDATE_MD5" profiled || exit $?
exit "$FAILED"
