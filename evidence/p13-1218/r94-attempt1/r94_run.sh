#!/bin/bash
set -u
A="${R94_ATTEMPT_DIR:-$HOME/r94-attempt1}"
V="$HOME/r62-attempt1/venv/bin/python"
PROBE="$A/r94_probe.py"
ANALYZER="$A/r94_analyze.py"
OCC_PROBE="$A/r94_occupancy_probe"
PROFILER_ROOT="${R94_PROFILER_ROOT:-/mnt/""models}"
PROFILER="$PROFILER_ROOT/radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3"
MODEL="$HOME/models/Phi-4-mini-instruct-q8full"
CURRENT_PYROOT="$HOME/r72-attempt2/candidate-python"
CANDIDATE_PYROOT="$HOME/r94-venv/lib/python3.14/site-packages"
CURRENT_REPO="$HOME/r72-packed-read-v2"
CANDIDATE_REPO="$HOME/r94-candidate"
CURRENT_SO="$CURRENT_PYROOT/mlx/lib/libmlx.so"
CANDIDATE_SO="$CANDIDATE_PYROOT/mlx/lib/libmlx.so"
CURRENT_MD5=6552c32444b5a7a4edced958511af1e9
CANDIDATE_MD5=23039c8fa8777db8ec83763fef442fc0
CURRENT_HEAD=8f68671939cc51b19cc868ba5c9e446c1154cfc8
CANDIDATE_HEAD=d4428f7d9473a36ad9015d6aa018ed0bcfb541ca
PROFILER_MD5=132cb6a860aa84f0457251da97f6aa73
CURRENT_SYMBOL=_ZN3mlx4core4rocm22kernel_sdpa_flash_wmmaI12hip_bfloat16Lb1ELi128ELi64ELi64EEEvPKT_S6_S6_PS4_PfNS1_12FAWmmaParamsE
CANDIDATE_SYMBOL=_ZN3mlx4core4rocm22kernel_sdpa_flash_wmmaI12hip_bfloat16Lb1ELi128ELi64ELi64EEEvPKT_S6_S6_PS4_PfS8_NS1_12FAWmmaParamsE
CAP_S=300
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MLX_ROCM_QMM_PATH_TRACE=1 R94_PRINT_LAUNCH=1
unset PYTHONPATH MLX_SDPA_NO_WMMA FA_PROFILE
ulimit -c 0
mkdir -p "$A/results" "$A/logs" "$A/raw"
log() { printf '%s\n' "$*" | tee -a "$A/session.log"; }
fail() { log "R94-ABORT $*"; exit 1; }
for path in "$V" "$PROBE" "$ANALYZER" "$OCC_PROBE" "$PROFILER" "$MODEL" "$CURRENT_SO" "$CANDIDATE_SO"; do
  test -e "$path" || fail "missing $path"
done
test -x "$V" || fail 'runtime Python is not executable'
test -x "$PROFILER" || fail 'profiler is not executable'
test -x "$OCC_PROBE" || fail 'occupancy probe is not executable'
test "$(git -C "$CURRENT_REPO" rev-parse HEAD)" = "$CURRENT_HEAD" || fail 'current source head mismatch'
test "$(git -C "$CANDIDATE_REPO" rev-parse HEAD)" = "$CANDIDATE_HEAD" || fail 'candidate source head mismatch'
test -z "$(git -C "$CURRENT_REPO" status --porcelain)" || fail 'current source worktree not clean'
test -z "$(git -C "$CANDIDATE_REPO" status --porcelain)" || fail 'candidate source worktree not clean'
test "$(md5sum "$CURRENT_SO" | awk '{print $1}')" = "$CURRENT_MD5" || fail 'current wheel md5 mismatch'
test "$(md5sum "$CANDIDATE_SO" | awk '{print $1}')" = "$CANDIDATE_MD5" || fail 'candidate wheel md5 mismatch'
test "$(md5sum "$PROFILER" | awk '{print $1}')" = "$PROFILER_MD5" || fail 'profiler md5 mismatch'
log "R94-PREFLIGHT current_md5=$CURRENT_MD5 candidate_md5=$CANDIDATE_MD5 current_head=$CURRENT_HEAD candidate_head=$CANDIDATE_HEAD profiler=$PROFILER profiler_md5=$PROFILER_MD5 tmpdir=$TMPDIR"

run_occupancy() {
  local label=$1 so=$2 new_smem=$3 symbol=$4 fatbin md5
  fatbin="$A/$label-fatbin.bin"
  if test ! -f "$fatbin"; then
    objcopy --dump-section .hip_fatbin="$fatbin" "$so" || fail "fatbin extraction failed for $label"
  fi
  md5=$(md5sum "$so" | awk '{print $1}')
  log "R94-OCCUPANCY-BEGIN arm=$label wheel_md5=$md5 requested_new_smem=$new_smem"
  env LD_LIBRARY_PATH="$(dirname "$so"):/opt/rocm/lib:/opt/rocm/lib64:${LD_LIBRARY_PATH:-}" \
    "$OCC_PROBE" "$so" "$new_smem" "$fatbin" "$symbol" >>"$A/session.log" 2>&1 || fail "occupancy probe failed for $label"
  log "R94-OCCUPANCY-END arm=$label"
}
run_occupancy current "$CURRENT_SO" 60420 "$CURRENT_SYMBOL"
run_occupancy candidate "$CANDIDATE_SO" 32768 "$CANDIDATE_SYMBOL"

exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then
  fail 'gpu.lock.1 held by another job'
fi
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
START_EPOCH=$(date +%s)
SESSION_SHELL_START=$SECONDS
FAILED=0
write_env() {
  local done_iso done_epoch elapsed os_elapsed shell_elapsed machine_time conflict
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  done_epoch=$(date +%s)
  elapsed=$((done_epoch - START_EPOCH))
  os_elapsed=$elapsed
  shell_elapsed=$((SECONDS - SESSION_SHELL_START))
  machine_time=$os_elapsed
  if test "$shell_elapsed" -gt "$machine_time"; then machine_time=$shell_elapsed; fi
  conflict=0
  if test "$os_elapsed" -ne "$shell_elapsed"; then conflict=1; fi
  {
    printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\n' "$START_ISO" "$START_EPOCH" "$done_iso" "$done_epoch"
    printf 'elapsed_s=%s\nos_elapsed_s=%s\nshell_elapsed_s=%s\nmachine_time_s=%s\nconflict=%s\n' "$elapsed" "$os_elapsed" "$shell_elapsed" "$machine_time" "$conflict"
    printf 'cap_s=%s\nfailed=%s\n' "$CAP_S" "$FAILED"
  } >"$A/session.env"
}
log "R94-SESSION-START iso=$START_ISO epoch=$START_EPOCH cap_s=$CAP_S arms=current,candidate order=current-a,candidate-a,current-b,candidate-b reps=6 cold_excluded=1"
write_env
run_unprofiled_control() {
  local run_name=control-unprofiled remaining out start_iso start_epoch shell_start rc done_iso done_epoch os_elapsed shell_elapsed machine_time conflict
  remaining=$((CAP_S - ($(date +%s) - START_EPOCH)))
  if test "$remaining" -le 0; then
    log "R94-CAP-STOP run=$run_name remaining_s=$remaining"
    FAILED=1
    return 124
  fi
  out="$A/raw/$run_name"
  mkdir -p "$out"
  start_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  start_epoch=$(date +%s)
  shell_start=$SECONDS
  log "R94-CONTROL-START run=$run_name arm=current mode=unprofiled iso=$start_iso epoch=$start_epoch wheel_md5=$CURRENT_MD5"
  (
    cd "$CURRENT_REPO" || exit 1
    env PYTHONPATH="$CURRENT_PYROOT" R89_PYROOT="$CURRENT_PYROOT" R70_REPO="$CURRENT_REPO" R70_EXPECTED_SO_MD5="$CURRENT_MD5" R70_BINARY_SOURCE="R94_${run_name}" R70_REQUIRE_RESIDENCY=1 R70_REPS=1 R70_OUTPUT_GATE=1 \
      timeout "$remaining" "$V" "$PROBE" phi4-mini "$MODEL" "$out" unprofiled
  ) >"$A/logs/$run_name.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" >"$A/results/$run_name.rc"
  if test -f "$out/phi4-mini-unprofiled.json"; then
    cp "$out/phi4-mini-unprofiled.json" "$A/results/$run_name.json"
  fi
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  done_epoch=$(date +%s)
  os_elapsed=$((done_epoch - start_epoch))
  shell_elapsed=$((SECONDS - shell_start))
  machine_time=$os_elapsed
  if test "$shell_elapsed" -gt "$machine_time"; then machine_time=$shell_elapsed; fi
  conflict=0
  if test "$os_elapsed" -ne "$shell_elapsed"; then conflict=1; fi
  {
    printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\n' "$start_iso" "$start_epoch" "$done_iso" "$done_epoch"
    printf 'elapsed_s=%s\nos_elapsed_s=%s\nshell_elapsed_s=%s\nmachine_time_s=%s\nconflict=%s\nrc=%s\n' "$os_elapsed" "$os_elapsed" "$shell_elapsed" "$machine_time" "$conflict" "$rc"
  } >"$A/results/$run_name.env"
  log "R94-CONTROL-DONE run=$run_name arm=current mode=unprofiled iso=$done_iso epoch=$done_epoch rc=$rc machine_time_s=$machine_time conflict=$conflict"
  if test "$rc" -ne 0; then FAILED=1; fi
  return 0
}
run_arm() {
  local run_name=$1 arm=$2 pyroot=$3 repo=$4 expected_md5=$5
  local remaining out trace start_iso start_epoch shell_start rc done_iso done_epoch os_elapsed shell_elapsed machine_time conflict
  remaining=$((CAP_S - ($(date +%s) - START_EPOCH)))
  if test "$remaining" -le 0; then
    log "R94-CAP-STOP run=$run_name remaining_s=$remaining"
    FAILED=1
    return 124
  fi
  out="$A/raw/$run_name"
  trace="$A/trace-$run_name"
  mkdir -p "$out" "$trace"
  start_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  start_epoch=$(date +%s)
  shell_start=$SECONDS
  log "R94-ARM-START run=$run_name arm=$arm mode=profiled iso=$start_iso epoch=$start_epoch timeout_s=$remaining reps=6 cold_excluded=1 wheel_md5=$expected_md5"
  (
    cd "$repo" || exit 1
    env PYTHONPATH="$pyroot" R89_PYROOT="$pyroot" R70_REPO="$repo" R70_EXPECTED_SO_MD5="$expected_md5" R70_BINARY_SOURCE="R94_${run_name}" R70_REQUIRE_RESIDENCY=1 R70_REPS=6 R70_OUTPUT_GATE=1 \
      timeout "$remaining" "$PROFILER" --kernel-trace -d "$trace" -f csv -- \
      "$V" "$PROBE" phi4-mini "$MODEL" "$out" unprofiled
  ) >"$A/logs/$run_name.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" >"$A/results/$run_name.rc"
  if test -f "$out/phi4-mini-unprofiled.json"; then
    cp "$out/phi4-mini-unprofiled.json" "$A/results/$run_name.json"
  fi
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  done_epoch=$(date +%s)
  os_elapsed=$((done_epoch - start_epoch))
  shell_elapsed=$((SECONDS - shell_start))
  machine_time=$os_elapsed
  if test "$shell_elapsed" -gt "$machine_time"; then machine_time=$shell_elapsed; fi
  conflict=0
  if test "$os_elapsed" -ne "$shell_elapsed"; then conflict=1; fi
  {
    printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\n' "$start_iso" "$start_epoch" "$done_iso" "$done_epoch"
    printf 'elapsed_s=%s\nos_elapsed_s=%s\nshell_elapsed_s=%s\nmachine_time_s=%s\nconflict=%s\nrc=%s\n' "$os_elapsed" "$os_elapsed" "$shell_elapsed" "$machine_time" "$conflict" "$rc"
  } >"$A/results/$run_name.env"
  log "R94-ARM-DONE run=$run_name arm=$arm mode=profiled iso=$done_iso epoch=$done_epoch rc=$rc os_elapsed_s=$os_elapsed shell_elapsed_s=$shell_elapsed machine_time_s=$machine_time conflict=$conflict"
  if test "$rc" -ne 0; then FAILED=1; fi
  return 0
}
run_unprofiled_control
run_arm current-a current "$CURRENT_PYROOT" "$CURRENT_REPO" "$CURRENT_MD5"
run_arm candidate-a candidate "$CANDIDATE_PYROOT" "$CANDIDATE_REPO" "$CANDIDATE_MD5"
run_arm current-b current "$CURRENT_PYROOT" "$CURRENT_REPO" "$CURRENT_MD5"
run_arm candidate-b candidate "$CANDIDATE_PYROOT" "$CANDIDATE_REPO" "$CANDIDATE_MD5"
write_env
"$V" "$ANALYZER" full "$A" >"$A/analyze.log" 2>&1
ANALYZE_RC=$?
printf 'analyze_rc=%s\n' "$ANALYZE_RC" >>"$A/session.env"
log "R94-SESSION-DONE iso=$(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$ANALYZE_RC failed=$FAILED"
exit "$ANALYZE_RC"
