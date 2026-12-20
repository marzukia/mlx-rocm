#!/bin/bash
set -u
A="${R83_ATTEMPT_DIR:-$HOME/r83-attempt1}"
V="$HOME/r62-attempt1/venv/bin/python"
PYROOT="$HOME/r72-attempt2/candidate-python"
REPO="$HOME/r72-packed-read-v2"
PROBE="$A/r83_probe.py"
ANALYZER="$A/r83_analyze.py"
PROFILER="$HOME/models/radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3"
MODEL="$HOME/models/Phi-4-mini-instruct-q8full"
EXPECTED_MD5=6552c32444b5a7a4edced958511af1e9
EXPECTED_HEAD=8f68671939cc51b19cc868ba5c9e446c1154cfc8
CAP_S=60
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 MLX_ROCM_QMM_PATH_TRACE=1
unset PYTHONPATH
ulimit -c 0
mkdir -p "$A/results"
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then
  echo 'R83-ABORT gpu.lock.1 held by another job'
  exit 8
fi
log() { printf '%s\n' "$*" | tee -a "$A/session.log"; }
fail() { log "R83-ABORT $*"; exit 1; }
test -x "$V" || fail 'missing Python'
test -f "$PROBE" || fail 'missing probe'
test -f "$ANALYZER" || fail 'missing analyzer'
test -x "$PROFILER" || fail 'missing rocprofv3'
test -d "$REPO" || fail 'missing source repo'
test -d "$MODEL" || fail 'missing model'
actual_head=$(git -C "$REPO" rev-parse HEAD)
test "$actual_head" = "$EXPECTED_HEAD" || fail "source head mismatch $actual_head"
test -z "$(git -C "$REPO" status --porcelain)" || fail 'source worktree not clean'
actual_md5=$(md5sum "$PYROOT/mlx/lib/libmlx.so" | awk '{print $1}')
test "$actual_md5" = "$EXPECTED_MD5" || fail "wheel md5 mismatch $actual_md5"
wheel_version=$(PYTHONPATH="$PYROOT" "$V" -c 'import importlib.metadata; print(importlib.metadata.version("mlx"))')
flag_grep_count=$(grep -R -F -o 'MLX_ROCM_WMMA_QMM' "$PYROOT/mlx" 2>/dev/null | wc -l)
log "R83-PREFLIGHT venv=$V wheel_version=$wheel_version wheel_md5=$actual_md5 repo_head=$actual_head flag_grep_count=$flag_grep_count profiler=$PROFILER tmpdir=$TMPDIR"
log 'R83-CONTRARY-SOURCE 2026-12-19 route-flip knob experience cost 5x and moved scores; digest leg mandatory; knob is not exempt'
session_start_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
session_start_epoch=$(date +%s)
session_shell_start=$SECONDS
log "R83-SESSION-START iso=$session_start_iso epoch=$session_start_epoch cap_s=$CAP_S arms=default,off reps=10 cold_excluded=1"
LAST_RC=0
run_arm() {
  arm=$1
  mode=$2
  if test "$arm" = off; then export MLX_ROCM_WMMA_QMM=0; else unset MLX_ROCM_WMMA_QMM; fi
  remaining=$((CAP_S - ( $(date +%s) - session_start_epoch )))
  if test "$remaining" -le 0; then
    log "R83-CAP-STOP arm=$arm mode=$mode remaining_s=$remaining"
    LAST_RC=124
    return 0
  fi
  timeout_s=$remaining
  if test "$mode" = dry; then out="$A/dry-$arm"; trace="$A/dry-trace-$arm"; else out="$A/raw-$arm"; trace="$A/trace-$arm"; fi
  mkdir -p "$out" "$trace"
  start_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ); start_epoch=$(date +%s); shell_start=$SECONDS
  binary_source="R83_${arm}_${mode}_0.32.3.dev20261220+8f686719"
  log "R83-COMMAND arm=$arm mode=$mode requested_allocation_bytes=117440512 command=\"env PYTHONPATH=$PYROOT R70_REPO=$REPO R70_EXPECTED_SO_MD5=$EXPECTED_MD5 R70_BINARY_SOURCE=$binary_source R70_REQUIRE_RESIDENCY=1 R70_REPS=10 timeout ${timeout_s}s $V $PROBE phi4-mini $MODEL $out unprofiled\""
  log "R83-ARM-START arm=$arm mode=$mode iso=$start_iso epoch=$start_epoch timeout_s=$timeout_s repo_head=$actual_head wheel_md5=$actual_md5 flag_value=${MLX_ROCM_WMMA_QMM-<absent>}"
  if test "$mode" = dry; then
    (
      cd "$REPO" || exit 1
      env PYTHONPATH="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$EXPECTED_MD5" R70_BINARY_SOURCE="$binary_source" R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=0 R72_G3_DRY_RUN=1 R72_G3_DRY_ALLOCATION_BYTES=117440512 timeout "$timeout_s" "$V" "$PROBE" phi4-mini "$MODEL" "$out" unprofiled
    ) >"$A/$arm-$mode.log" 2>&1
  else
    (
      cd "$REPO" || exit 1
      env PYTHONPATH="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$EXPECTED_MD5" R70_BINARY_SOURCE="$binary_source" R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=1 timeout "$timeout_s" "$PROFILER" --kernel-trace -d "$trace" -f csv -- "$V" "$PROBE" phi4-mini "$MODEL" "$out" unprofiled
    ) >"$A/$arm-$mode.log" 2>&1
  fi
  LAST_RC=$?
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ); done_epoch=$(date +%s)
  os_elapsed=$((done_epoch - start_epoch)); shell_elapsed=$((SECONDS - shell_start)); machine_time=$os_elapsed
  if test "$shell_elapsed" -gt "$machine_time"; then machine_time=$shell_elapsed; fi
  conflict=0; if test "$os_elapsed" -ne "$shell_elapsed"; then conflict=1; fi
  log "R83-ARM-DONE arm=$arm mode=$mode iso=$done_iso epoch=$done_epoch rc=$LAST_RC os_elapsed_s=$os_elapsed shell_elapsed_s=$shell_elapsed machine_time_s=$machine_time conflict=$conflict"
  if test "$mode" != dry && test -f "$out/phi4-mini-unprofiled.json"; then
    cp "$out/phi4-mini-unprofiled.json" "$A/results/$arm.json"
    printf '%s\n' "$LAST_RC" >"$A/results/$arm.rc"
  fi
  return 0
}
run_arm default dry
 dry_default_rc=$LAST_RC
run_arm off dry
 dry_off_rc=$LAST_RC
log "R83-DRY-DONE default_rc=$dry_default_rc off_rc=$dry_off_rc requested_allocation_bytes=117440512"
if test "$dry_default_rc" -eq 0 && test "$dry_off_rc" -eq 0; then
  run_arm default measured
  run_arm off measured
else
  log 'R83-SESSION-STOP dry_failure=1'
fi
"$V" "$ANALYZER" full "$A" >"$A/analyze.log" 2>&1
analyze_rc=$?
done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ); done_epoch=$(date +%s)
os_elapsed=$((done_epoch - session_start_epoch)); shell_elapsed=$((SECONDS - session_shell_start)); machine_time=$os_elapsed
if test "$shell_elapsed" -gt "$machine_time"; then machine_time=$shell_elapsed; fi
conflict=0; if test "$os_elapsed" -ne "$shell_elapsed"; then conflict=1; fi
printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\nelapsed_s=%s\nos_elapsed_s=%s\nshell_elapsed_s=%s\nmachine_time_s=%s\nconflict=%s\nanalyze_rc=%s\n' "$session_start_iso" "$session_start_epoch" "$done_iso" "$done_epoch" "$shell_elapsed" "$os_elapsed" "$shell_elapsed" "$machine_time" "$conflict" "$analyze_rc" >"$A/session.env"
log "R83-SESSION-DONE iso=$done_iso epoch=$done_epoch os_elapsed_s=$os_elapsed shell_elapsed_s=$shell_elapsed machine_time_s=$machine_time conflict=$conflict analyze_rc=$analyze_rc"
# Re-run after the session stamps exist so the terminal carries the final metadata.
"$V" "$ANALYZER" full "$A" >>"$A/analyze.log" 2>&1
final_analyze_rc=$?
printf 'analyze_rc=%s\nfinal_analyze_rc=%s\n' "$analyze_rc" "$final_analyze_rc" >>"$A/session.env"
exit 0
