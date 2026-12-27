#!/bin/bash
set -u
A="${R79_ATTEMPT_DIR:-$HOME/r79-attempt1}"
V="$HOME/r62-attempt1/venv/bin/python"
PROBE="$A/r70_probe.py"
ANALYZER="$A/r79_analyze.py"
BOARD_MD5=7f741814096164ab1883328c11882965
BOARD_VERSION=0.32.3.dev20261219+6312ad6c
BOARD_HEAD=6312ad6caa61cd0ac3103a50b44f91c49a9c48e5
CANDIDATE_HEAD=ad68af9ff436161a419f2438e5823c3e5a9dc344
MODEL="$HOME/models/Phi-4-mini-instruct-q8full"
CAP_S=720
ARM_TIMEOUT=90
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
ulimit -c 0
mkdir -p "$A/board-python"
if test ! -e "$A/board-python/mlx"; then ln -s "$HOME/r63-attempt4/board-mlx" "$A/board-python/mlx"; fi
if test ! -f "$PROBE" || test ! -f "$ANALYZER" || test ! -x "$V"; then
  echo 'R79-ABORT missing probe, analyzer, or candidate venv'
  exit 4
fi
candidate_md5=$(md5sum "$A/candidate-python/mlx/lib/libmlx.so" | awk '{print $1}')
recorded_md5=$(cat "$A/wheel.so.md5")
candidate_version=$(PYTHONPATH="$A/candidate-python" "$V" -c 'import importlib.metadata; print(importlib.metadata.version("mlx"))')
recorded_version=$(cat "$A/wheel.version")
if test "$candidate_md5" != "$recorded_md5" || test "$candidate_version" != "$recorded_version"; then
  echo 'R79-ABORT candidate wheel mismatch'
  exit 5
fi
if test "$(git -C "$HOME/r73b-board-6312ad6" rev-parse HEAD)" != "$BOARD_HEAD" || test "$(git -C "$HOME/r79-register-attention" rev-parse HEAD)" != "$CANDIDATE_HEAD"; then
  echo 'R79-ABORT source head mismatch'
  exit 6
fi
if test -n "$(git -C "$HOME/r73b-board-6312ad6" status --porcelain)" || test -n "$(git -C "$HOME/r79-register-attention" status --porcelain)"; then
  echo 'R79-ABORT source worktree not clean'
  exit 7
fi
board_md5=$(md5sum "$A/board-python/mlx/lib/libmlx.so" | awk '{print $1}')
if test "$board_md5" != "$BOARD_MD5"; then
  echo "R79-ABORT board wheel mismatch $board_md5"
  exit 8
fi
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then
  echo 'R79-ABORT gpu.lock.1 held by another job'
  exit 9
fi
log() { printf '%s\n' "$*" | tee -a "$A/session.log"; }
if test -f "$A/session.start.epoch"; then session_start=$(cat "$A/session.start.epoch"); else session_start=$(date +%s); fi
log "R79-SESSION-START $(date -u +%Y-%m-%dT%H:%M:%SZ) cap=${CAP_S}s processes=4 reps=10"
log "R79-WHEEL board md5=$BOARD_MD5 version=$BOARD_VERSION candidate md5=$candidate_md5 version=$candidate_version"
resolve_arm() {
  arm=$1
  if test "$arm" = board; then
    repo="$HOME/r73b-board-6312ad6"
    pythonpath="$A/board-python"
    expected_md5=$BOARD_MD5
    version=$BOARD_VERSION
    require=0
  else
    repo="$HOME/r79-register-attention"
    pythonpath="$A/candidate-python"
    expected_md5=$candidate_md5
    version=$candidate_version
    require=1
  fi
}
print_command() {
  arm=$1
  process=$2
  resolve_arm "$arm"
  printf 'R79-PREFLIGHT-COMMAND arm=%s process=%s requested_allocation_bytes=117440512 attention_scratch_per_workgroup_bytes=16384 command="env PYTHONPATH=%s R70_REPO=%s R70_EXPECTED_SO_MD5=%s R70_BINARY_SOURCE=R79_%s_%s R70_REQUIRE_RESIDENCY=%s R70_REPS=10 R70_OUTPUT_GATE=1 timeout %ss %s %s phi4-mini %s %s unprofiled"\n' "$arm" "$process" "$pythonpath" "$repo" "$expected_md5" "$arm" "$version" "$require" "$ARM_TIMEOUT" "$V" "$PROBE" "$MODEL" "$A/phi4-mini-$arm-process$process-raw" | tee -a "$A/session.log"
}
print_plan() {
  printf 'R79-PREFLIGHT-WHEEL board_md5=%s candidate_md5=%s\n' "$board_md5" "$candidate_md5" | tee -a "$A/session.log"
  printf 'R79-PREFLIGHT-PLAN measured_processes=4 arms=board,candidate processes_per_arm=2 reps_per_process=10 shape_gate=152.4-157.8_ms caps=%ss\n' "$CAP_S" | tee -a "$A/session.log"
  for arm in board candidate; do for process in 1 2; do print_command "$arm" "$process"; done; done
}
run_dry() {
  arm=$1
  resolve_arm "$arm"
  out="$A/dry-$arm-process1-raw"
  mkdir -p "$out"
  (
    cd "$repo" || exit 1
    PYTHONPATH="$pythonpath" R70_REPO="$repo" R70_EXPECTED_SO_MD5="$expected_md5" R70_BINARY_SOURCE="R79_DRY_${arm}_${version}" R70_REQUIRE_RESIDENCY="$require" R70_REPS=10 R70_OUTPUT_GATE=0 R72_G3_DRY_RUN=1 R72_G3_DRY_ALLOCATION_BYTES=117440512 timeout "${ARM_TIMEOUT}s" "$V" "$PROBE" phi4-mini "$MODEL" "$out" unprofiled
  ) >"$A/dry-$arm-process1-run.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" >"$A/dry-$arm-process1-run.rc"
  log "R79-PREFLIGHT-DRY-DONE arm=$arm rc=$rc requested_allocation_bytes=117440512"
  return "$rc"
}
run_arm() {
  arm=$1
  process=$2
  elapsed=$(( $(date +%s) - session_start ))
  if test "$elapsed" -ge "$CAP_S"; then
    log "R79-SESSION-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) cap_stop=1 elapsed_s=$elapsed"
    exit 124
  fi
  resolve_arm "$arm"
  out="$A/phi4-mini-$arm-process$process-raw"
  mkdir -p "$out"
  log "R79-ARM-START face=phi4-mini arm=$arm process=$process repo_head=$(git -C "$repo" rev-parse HEAD) wheel_md5=$expected_md5 wheel_version=$version"
  (
    cd "$repo" || exit 1
    PYTHONPATH="$pythonpath" R70_REPO="$repo" R70_EXPECTED_SO_MD5="$expected_md5" R70_BINARY_SOURCE="R79_${arm}_${version}" R70_REQUIRE_RESIDENCY="$require" R70_REPS=10 R70_OUTPUT_GATE=1 timeout "${ARM_TIMEOUT}s" "$V" "$PROBE" phi4-mini "$MODEL" "$out" unprofiled
  ) >"$A/phi4-mini-$arm-process$process-run.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" >"$A/phi4-mini-$arm-process$process-run.rc"
  log "R79-ARM-DONE face=phi4-mini arm=$arm process=$process rc=$rc elapsed_s=$(( $(date +%s) - session_start ))"
  return 0
}
if test "${R79_RESUME:-0}" != 1; then
  print_plan
  run_dry board || { log "R79-SESSION-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) dry_stop=1"; exit 1; }
  run_dry candidate || { log "R79-SESSION-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) dry_stop=1"; exit 1; }
  run_arm board 1
  run_arm board 2
fi
"$V" "$ANALYZER" shape "$A" >"$A/shape-analyze.log" 2>&1
shape_rc=$?
if test "$shape_rc" -ne 0; then
  log "R79-SESSION-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) gate_stop=1 reason=SHAPE_NON_GRADED elapsed_s=$(( $(date +%s) - session_start ))"
  exit "$shape_rc"
fi
run_arm candidate 1
run_arm candidate 2
"$V" "$ANALYZER" full "$A" >"$A/full-analyze.log" 2>&1
gate_rc=$?
log "R79-GATE-DONE rc=$gate_rc elapsed_s=$(( $(date +%s) - session_start ))"
log "R79-SESSION-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) gate_stop=$gate_rc elapsed_s=$(( $(date +%s) - session_start ))"
exit "$gate_rc"
