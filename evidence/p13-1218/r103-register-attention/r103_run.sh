#!/bin/bash
set -u
A="${R103_ATTEMPT_DIR:-$HOME/r103-attempt1}"
CONTROL_REPO="${R103_CONTROL_REPO:-$HOME/r73b-board-6312ad6}"
CANDIDATE_REPO="${R103_CANDIDATE_REPO:-$HOME/r79-register-attention}"
CONTROL_PYROOT="${R103_CONTROL_PYROOT:-$HOME/r79-attempt1/board-python}"
CANDIDATE_PYROOT="${R103_CANDIDATE_PYROOT:-$HOME/r103-venv/lib/python3.14/site-packages}"
PY="${R103_PYTHON:-$HOME/r62-attempt1/venv/bin/python}"
PROBE="${R103_PROBE:-$HOME/r87-attempt1/r70_probe.py}"
PROFILER="${R103_PROFILER:-$MODELS/radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3}"
MODEL="${R103_MODEL:-$HOME/models/Phi-4-mini-instruct-q8full}"
CONTROL_MD5=7f741814096164ab1883328c11882965
CANDIDATE_MD5=6f67866e9dd1345dddc0412b82afd469
CONTROL_HEAD=6312ad6caa61cd0ac3103a50b44f91c49a9c48e5
CANDIDATE_HEAD=ad68af9ff436161a419f2438e5823c3e5a9dc344
CAP_S="${R103_RUN_CAP_S:-120}"
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
unset PYTHONPATH MLX_SDPA_NO_WMMA FA_PROFILE MLX_ROCM_LAYOUT_FUSED_STAGING
ulimit -c 0
mkdir -p "$A/raw" "$A/logs" "$A/results"
log() { printf '%s\n' "$*" | tee -a "$A/session.log"; }
fail() { log "R103-ABORT $*"; exit 1; }
for path in "$PY" "$PROBE" "$PROFILER" "$MODEL" "$CONTROL_PYROOT/mlx/lib/libmlx.so" "$CANDIDATE_PYROOT/mlx/lib/libmlx.so"; do test -e "$path" || fail "missing $path"; done
test "$(git -C "$CONTROL_REPO" rev-parse HEAD)" = "$CONTROL_HEAD" || fail 'control head mismatch'
test "$(git -C "$CANDIDATE_REPO" rev-parse HEAD)" = "$CANDIDATE_HEAD" || fail 'candidate head mismatch'
test -z "$(git -C "$CONTROL_REPO" status --porcelain)" || fail 'control worktree not clean'
test -z "$(git -C "$CANDIDATE_REPO" status --porcelain)" || fail 'candidate worktree not clean'
test "$(md5sum "$CONTROL_PYROOT/mlx/lib/libmlx.so" | cut -d' ' -f1)" = "$CONTROL_MD5" || fail 'control wheel mismatch'
test "$(md5sum "$CANDIDATE_PYROOT/mlx/lib/libmlx.so" | cut -d' ' -f1)" = "$CANDIDATE_MD5" || fail 'candidate wheel mismatch'
PROFILER_MD5=$(md5sum "$PROFILER" | cut -d' ' -f1)
log "R103-PREFLIGHT profiler=$PROFILER profiler_md5=$PROFILER_MD5"
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then fail 'gpu.lock.1 held by another job'; fi
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
START_EPOCH=$(date +%s)
FAILED=0
write_env() {
  local done_iso done_epoch elapsed
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ); done_epoch=$(date +%s); elapsed=$((done_epoch - START_EPOCH))
  { printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\nelapsed_s=%s\ncap_s=%s\nfailed=%s\n' "$START_ISO" "$START_EPOCH" "$done_iso" "$done_epoch" "$elapsed" "$CAP_S" "$FAILED"; } >"$A/session.env"
}
trap write_env EXIT
log "R103-SESSION-START iso=$START_ISO epoch=$START_EPOCH cap_s=$CAP_S arms=control-unprofiled,candidate-unprofiled,control-profiled,candidate-profiled reps=10"
run_arm() {
  local run_name=$1 arm=$2 repo=$3 pyroot=$4 expected_md5=$5 mode=$6 require=$7
  local remaining out trace start_iso start_epoch rc done_iso done_epoch elapsed
  remaining=$((CAP_S - ($(date +%s) - START_EPOCH)))
  if [ "$remaining" -le 0 ]; then FAILED=1; log "R103-CAP-STOP run=$run_name"; return 124; fi
  out="$A/raw/$run_name"; trace="$A/trace-$run_name"; mkdir -p "$out" "$trace"
  start_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ); start_epoch=$(date +%s)
  log "R103-ARM-START run=$run_name arm=$arm mode=$mode iso=$start_iso epoch=$start_epoch timeout_s=$remaining reps=10 wheel_md5=$expected_md5"
  if [ "$mode" = profiled ]; then
    (
      cd "$repo" || exit 1
      env PYTHONPATH="$pyroot" R89_PYROOT="$pyroot" R70_REPO="$repo" R70_EXPECTED_SO_MD5="$expected_md5" R70_BINARY_SOURCE="R103_${run_name}" R70_REQUIRE_RESIDENCY="$require" R70_REPS=10 R70_OUTPUT_GATE=1 MLX_COUNT_COPIES=1 MLX_ROCM_QMM_PATH_TRACE=1 R94_PRINT_LAUNCH=1 \
        timeout "$remaining" "$PROFILER" --kernel-trace -d "$trace" -f csv -- "$PY" "$PROBE" phi4-mini "$MODEL" "$out" unprofiled
    ) >"$A/logs/$run_name.log" 2>&1
  else
    (
      cd "$repo" || exit 1
      env PYTHONPATH="$pyroot" R89_PYROOT="$pyroot" R70_REPO="$repo" R70_EXPECTED_SO_MD5="$expected_md5" R70_BINARY_SOURCE="R103_${run_name}" R70_REQUIRE_RESIDENCY="$require" R70_REPS=10 R70_OUTPUT_GATE=1 \
        timeout "$remaining" "$PY" "$PROBE" phi4-mini "$MODEL" "$out" unprofiled
    ) >"$A/logs/$run_name.log" 2>&1
  fi
  rc=$?
  printf '%s\n' "$rc" >"$A/results/$run_name.rc"
  if [ -f "$out/phi4-mini-unprofiled.json" ]; then cp "$out/phi4-mini-unprofiled.json" "$A/results/$run_name.json"; fi
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ); done_epoch=$(date +%s); elapsed=$((done_epoch - start_epoch))
  { printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\nelapsed_s=%s\nrc=%s\n' "$start_iso" "$start_epoch" "$done_iso" "$done_epoch" "$elapsed" "$rc"; } >"$A/results/$run_name.env"
  log "R103-ARM-DONE run=$run_name arm=$arm mode=$mode iso=$done_iso epoch=$done_epoch elapsed_s=$elapsed rc=$rc"
  if [ "$rc" -ne 0 ]; then FAILED=1; return "$rc"; fi
  return 0
}
run_arm control-unprofiled control "$CONTROL_REPO" "$CONTROL_PYROOT" "$CONTROL_MD5" unprofiled 0 || exit $?
run_arm candidate-unprofiled candidate "$CANDIDATE_REPO" "$CANDIDATE_PYROOT" "$CANDIDATE_MD5" unprofiled 1 || exit $?
run_arm control-profiled control "$CONTROL_REPO" "$CONTROL_PYROOT" "$CONTROL_MD5" profiled 0 || exit $?
run_arm candidate-profiled candidate "$CANDIDATE_REPO" "$CANDIDATE_PYROOT" "$CANDIDATE_MD5" profiled 1 || exit $?
log "R103-SESSION-DONE iso=$(date -u +%Y-%m-%dT%H:%M:%SZ) failed=$FAILED"
exit "$FAILED"
