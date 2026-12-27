#!/bin/bash
set -u
A="${R80_ATTEMPT_DIR:-$HOME/r80-attempt1}"
V="$HOME/r62-attempt1/venv/bin/python"
PROBE="$A/r70_probe.py"
ANALYZER="$A/r80_analyze.py"
BOARD_MD5=7f741814096164ab1883328c11882965
BOARD_VERSION=0.32.3.dev20261219+6312ad6c
BOARD_HEAD=6312ad6caa61cd0ac3103a50b44f91c49a9c48e5
ATT_MD5=6f67866e9dd1345dddc0412b82afd469
ATT_VERSION=0.32.3.dev20261220+ad68af9f
ATT_HEAD=ad68af9ff436161a419f2438e5823c3e5a9dc344
MODEL="$HOME/models/Phi-4-mini-instruct-q8full"
CAP_S=600
ARM_TIMEOUT=90
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
ulimit -c 0
mkdir -p "$A/board-python" "$A/attention-python" "$A/results"
if test ! -e "$A/board-python/mlx"; then ln -s "$HOME/r63-attempt4/board-mlx" "$A/board-python/mlx"; fi
if test ! -e "$A/attention-python/mlx"; then ln -s "$HOME/r79-attempt1/candidate-python/mlx" "$A/attention-python/mlx"; fi
cp -a "$HOME"/r79-attempt1/candidate-python/mlx-*.dist-info "$A/attention-python/"
if test ! -f "$PROBE" || test ! -f "$ANALYZER" || test ! -x "$V"; then
  echo 'R80-ABORT missing probe, analyzer, or Python'
  exit 4
fi
board_md5=$(md5sum "$A/board-python/mlx/lib/libmlx.so" | awk '{print $1}')
att_md5=$(md5sum "$A/attention-python/mlx/lib/libmlx.so" | awk '{print $1}')
att_version=$(PYTHONPATH="$A/attention-python" "$V" -c 'import importlib.metadata; print(importlib.metadata.version("mlx"))')
if test "$board_md5" != "$BOARD_MD5" || test "$att_md5" != "$ATT_MD5" || test "$att_version" != "$ATT_VERSION"; then
  echo 'R80-ABORT wheel mismatch'
  exit 5
fi
if test "$(git -C "$HOME/r73b-board-6312ad6" rev-parse HEAD)" != "$BOARD_HEAD" || test "$(git -C "$HOME/r79-register-attention" rev-parse HEAD)" != "$ATT_HEAD"; then
  echo 'R80-ABORT source head mismatch'
  exit 6
fi
if test -n "$(git -C "$HOME/r73b-board-6312ad6" status --porcelain)" || test -n "$(git -C "$HOME/r79-register-attention" status --porcelain)"; then
  echo 'R80-ABORT source worktree not clean'
  exit 7
fi
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then
  echo 'R80-ABORT gpu.lock.1 held by another job'
  exit 8
fi
log() { printf '%s\n' "$*" | tee -a "$A/session.log"; }
resolve_arm() {
  arm=$1
  if test "$arm" = board; then
    repo="$HOME/r73b-board-6312ad6"; pythonpath="$A/board-python"; expected_md5=$BOARD_MD5; version=$BOARD_VERSION; require=0
  else
    repo="$HOME/r79-register-attention"; pythonpath="$A/attention-python"; expected_md5=$ATT_MD5; version=$ATT_VERSION; require=1
  fi
}
print_command() {
  round=$1; arm=$2; process=$3
  resolve_arm "$arm"
  printf 'R80-PREFLIGHT-COMMAND run=r%s-%s-p%s requested_allocation_bytes=117440512 command="env PYTHONPATH=%s R70_REPO=%s R70_EXPECTED_SO_MD5=%s R70_BINARY_SOURCE=R80_r%s-%s-p%s_%s R70_REQUIRE_RESIDENCY=%s R70_REPS=10 R70_OUTPUT_GATE=1 timeout %ss %s %s phi4-mini %s %s unprofiled"\n' "$round" "$arm" "$process" "$pythonpath" "$repo" "$expected_md5" "$round" "$arm" "$process" "$version" "$require" "$ARM_TIMEOUT" "$V" "$PROBE" "$MODEL" "$A/phi4-mini-$arm-r$round-p$process-raw" | tee -a "$A/session.log"
}
print_plan() {
  printf 'R80-PREFLIGHT-WHEEL board_md5=%s attention_md5=%s\n' "$board_md5" "$att_md5" | tee -a "$A/session.log"
  printf 'R80-PREFLIGHT-PLAN processes=12 rounds=3 processes_per_arm_per_round=2 reps_per_process=10 cap=%ss shape_band=152.4-157.8_ms spread_limit=20.26_ms\n' "$CAP_S" | tee -a "$A/session.log"
  for round in 1 2 3; do
    if test "$round" = 2; then arms='attention board'; else arms='board attention'; fi
    for arm in $arms; do for process in 1 2; do print_command "$round" "$arm" "$process"; done; done
  done
}
run_dry() {
  arm=$1
  resolve_arm "$arm"
  out="$A/dry-$arm-raw"; mkdir -p "$out"
  (
    cd "$repo" || exit 1
    PYTHONPATH="$pythonpath" R70_REPO="$repo" R70_EXPECTED_SO_MD5="$expected_md5" R70_BINARY_SOURCE="R80_DRY_${arm}_${version}" R70_REQUIRE_RESIDENCY="$require" R70_REPS=10 R70_OUTPUT_GATE=0 R72_G3_DRY_RUN=1 R72_G3_DRY_ALLOCATION_BYTES=117440512 timeout "${ARM_TIMEOUT}s" "$V" "$PROBE" phi4-mini "$MODEL" "$out" unprofiled
  ) >"$A/dry-$arm-run.log" 2>&1
  rc=$?; printf '%s\n' "$rc" >"$A/dry-$arm-run.rc"
  log "R80-PREFLIGHT-DRY-DONE arm=$arm rc=$rc requested_allocation_bytes=117440512"
  return "$rc"
}
run_arm() {
  round=$1; arm=$2; process=$3
  resolve_arm "$arm"
  now=$(date +%s); remaining=$((CAP_S - (now - session_start_epoch)))
  if test "$remaining" -le 0; then
    log "R80-CAP-STOP run=r$round-$arm-p$process remaining_s=$remaining"
    return 124
  fi
  timeout_s=$remaining; if test "$timeout_s" -gt "$ARM_TIMEOUT"; then timeout_s=$ARM_TIMEOUT; fi
  runid="r$round-$arm-p$process"
  out="$A/phi4-mini-$arm-r$round-p$process-raw"; mkdir -p "$out"
  start_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ); start_epoch=$(date +%s); shell_start=$SECONDS
  log "R80-ARM-START run=$runid iso=$start_iso epoch=$start_epoch timeout_s=$timeout_s repo_head=$(git -C "$repo" rev-parse HEAD) wheel_md5=$expected_md5 wheel_version=$version"
  (
    cd "$repo" || exit 1
    PYTHONPATH="$pythonpath" R70_REPO="$repo" R70_EXPECTED_SO_MD5="$expected_md5" R70_BINARY_SOURCE="R80_${runid}_${version}" R70_REQUIRE_RESIDENCY="$require" R70_REPS=10 R70_OUTPUT_GATE=1 timeout "${timeout_s}s" "$V" "$PROBE" phi4-mini "$MODEL" "$out" unprofiled
  ) >"$A/phi4-mini-$arm-r$round-p$process-run.log" 2>&1
  rc=$?; printf '%s\n' "$rc" >"$A/phi4-mini-$arm-r$round-p$process-run.rc"
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ); done_epoch=$(date +%s)
  os_elapsed=$((done_epoch - start_epoch)); shell_elapsed=$((SECONDS - shell_start)); machine_time=$os_elapsed
  if test "$shell_elapsed" -gt "$machine_time"; then machine_time=$shell_elapsed; fi
  conflict=0; if test "$os_elapsed" -ne "$shell_elapsed"; then conflict=1; fi
  log "R80-ARM-DONE run=$runid iso=$done_iso epoch=$done_epoch rc=$rc os_elapsed_s=$os_elapsed shell_elapsed_s=$shell_elapsed machine_time_s=$machine_time conflict=$conflict"
  if test -f "$out/phi4-mini-unprofiled.json"; then cp "$out/phi4-mini-unprofiled.json" "$A/results/$runid.json"; fi
  printf '%s\n' "$rc" >"$A/results/$runid.rc"
  return 0
}
run_session() {
  label=$1
  session_start_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ); session_start_epoch=$(date +%s); session_shell_start=$SECONDS
  log "R80-SESSION-START label=$label iso=$session_start_iso epoch=$session_start_epoch cap_s=$CAP_S processes=12 reps=10"
  for round in 1 2 3; do
    if test "$round" = 2; then arms='attention board'; else arms='board attention'; fi
    for arm in $arms; do for process in 1 2; do run_arm "$round" "$arm" "$process"; done; done
  done
  "$V" "$ANALYZER" full "$A" "$label" >"$A/$label-analyze.log" 2>&1
  analyze_rc=$?
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ); done_epoch=$(date +%s)
  os_elapsed=$((done_epoch - session_start_epoch)); shell_elapsed=$((SECONDS - session_shell_start)); machine_time=$os_elapsed
  if test "$shell_elapsed" -gt "$machine_time"; then machine_time=$shell_elapsed; fi
  conflict=0; if test "$os_elapsed" -ne "$shell_elapsed"; then conflict=1; fi
  printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\nelapsed_s=%s\nos_elapsed_s=%s\nshell_elapsed_s=%s\nmachine_time_s=%s\nconflict=%s\nanalyze_rc=%s\n' "$session_start_iso" "$session_start_epoch" "$done_iso" "$done_epoch" "$shell_elapsed" "$os_elapsed" "$shell_elapsed" "$machine_time" "$conflict" "$analyze_rc" >"$A/$label-session.env"
  log "R80-SESSION-DONE label=$label iso=$done_iso epoch=$done_epoch os_elapsed_s=$os_elapsed shell_elapsed_s=$shell_elapsed machine_time_s=$machine_time conflict=$conflict analyze_rc=$analyze_rc"
  return 0
}
print_plan
run_dry board || { log 'R80-SESSION-DONE dry_stop=1'; exit 1; }
run_dry attention || { log 'R80-SESSION-DONE dry_stop=1'; exit 1; }
run_session attempt1
status=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status", ""))' "$A/attempt1-results.json" 2>/dev/null)
if test "$status" = R80_CONTESTED; then
  log 'R80-REPEAT-ORDER one repeat permitted by contamination control'
  run_session attempt2
  status=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status", ""))' "$A/attempt2-results.json" 2>/dev/null)
  cp "$A/attempt2-results.json" "$A/r80-results.json"
  cp "$A/attempt2-terminal.md" "$A/terminal.md"
else
  cp "$A/attempt1-results.json" "$A/r80-results.json"
  cp "$A/attempt1-terminal.md" "$A/terminal.md"
fi
printf '%s\n' "$status" >"$A/r80-status.txt"
exit 0
