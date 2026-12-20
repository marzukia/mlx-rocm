#!/bin/bash
set -u
A="${R77_DIR:-$HOME/r77-attempt1}"
V="$HOME/r62-attempt1/venv/bin/python"
PROBE="$A/r70_probe.py"
ANALYZER="$A/r77_analyze.py"
BOARD_MD5=7f741814096164ab1883328c11882965
BOARD_VERSION=0.32.3.dev20261219+6312ad6c
BOARD_HEAD=6312ad6caa61cd0ac3103a50b44f91c49a9c48e5
CANDIDATE_MD5=6552c32444b5a7a4edced958511af1e9
CANDIDATE_VERSION=0.32.3.dev20261220+8f686719
CANDIDATE_HEAD=8f68671939cc51b19cc868ba5c9e446c1154cfc8
GEMMA_MODEL="$HOME/models/gemma-4-e4b-it-4bit"
NEMOTRON_MODEL="$HOME/models/Nemotron-3.5-Bolt-E4B-4bit"
QWEN35_MODEL="$HOME/.cache/huggingface/hub/models--mlx-community--Qwen3.5-4B-4bit/snapshots/0e7ffd5c629ef7719d4cbc04069232580bfa9d9c"
LLAMA32_MODEL="$HOME/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e"
PHI4_MODEL="$HOME/models/Phi-4-mini-instruct-q8full"
CAP_S=300
ARM_TIMEOUT=90
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
ulimit -c 0
mkdir -p "$A/board-python" "$A/candidate-python"
if [ ! -e "$A/board-python/mlx" ]; then ln -s "$HOME/r63-attempt4/board-mlx" "$A/board-python/mlx"; fi
if [ ! -e "$A/candidate-python/mlx" ]; then ln -s "$HOME/r72-attempt2/candidate-python/mlx" "$A/candidate-python/mlx"; fi
if [ ! -f "$PROBE" ] || [ ! -f "$ANALYZER" ]; then
  echo 'R77-ABORT missing probe or analyzer'
  exit 4
fi
board_md5=$(md5sum "$A/board-python/mlx/lib/libmlx.so" | awk '{print $1}')
candidate_md5=$(md5sum "$A/candidate-python/mlx/lib/libmlx.so" | awk '{print $1}')
if [ "$board_md5" != "$BOARD_MD5" ] || [ "$candidate_md5" != "$CANDIDATE_MD5" ]; then
  printf '%s\n' "R77-ABORT wheel mismatch board=$board_md5 candidate=$candidate_md5"
  exit 4
fi
if [ "$(git -C "$HOME/r73b-board-6312ad6" rev-parse HEAD)" != "$BOARD_HEAD" ] || [ "$(git -C "$HOME/r72-packed-read-v2" rev-parse HEAD)" != "$CANDIDATE_HEAD" ]; then
  echo 'R77-ABORT repo head mismatch'
  exit 5
fi
if [ -n "$(git -C "$HOME/r73b-board-6312ad6" status --porcelain)" ] || [ -n "$(git -C "$HOME/r72-packed-read-v2" status --porcelain)" ]; then
  echo 'R77-ABORT source worktree not clean'
  exit 6
fi
resolve_arm() {
  face=$1
  arm=$2
  if [ "$arm" = board ]; then
    repo="$HOME/r73b-board-6312ad6"
    pythonpath="$A/board-python"
    expected_md5=$BOARD_MD5
    version=$BOARD_VERSION
    require=0
  else
    repo="$HOME/r72-packed-read-v2"
    pythonpath="$A/candidate-python"
    expected_md5=$CANDIDATE_MD5
    version=$CANDIDATE_VERSION
    require=1
  fi
  case "$face" in
    gemma-4-e4b) model="$GEMMA_MODEL" ;;
    nemotron-e4b) model="$NEMOTRON_MODEL" ;;
    qwen35-4b) model="$QWEN35_MODEL" ;;
    llama32-3b) model="$LLAMA32_MODEL" ;;
    phi4-mini) model="$PHI4_MODEL" ;;
    *) echo "R77-ABORT unknown face=$face"; exit 7 ;;
  esac
}
print_command() {
  face=$1
  arm=$2
  process=$3
  resolve_arm "$face" "$arm"
  printf 'R77-PREFLIGHT-COMMAND face=%s arm=%s process=%s requested_allocation_bytes=117440512 command="env PYTHONPATH=%s R70_REPO=%s R70_EXPECTED_SO_MD5=%s R70_BINARY_SOURCE=R77_%s_%s R70_REQUIRE_RESIDENCY=%s R70_REPS=10 R70_OUTPUT_GATE=0 timeout 90s %s %s %s %s %s unprofiled"\n' "$face" "$arm" "$process" "$pythonpath" "$repo" "$expected_md5" "$arm" "$version" "$require" "$V" "$PROBE" "$face" "$model" "$A/$face-$arm-process$process-raw"
}
print_plan() {
  printf 'R77-PREFLIGHT-WHEEL board_md5=%s candidate_md5=%s\n' "$board_md5" "$candidate_md5"
  printf 'R77-PREFLIGHT-ANALYZER path=%s md5=%s\n' "$ANALYZER" "$(md5sum "$ANALYZER" | awk '{print $1}')"
  printf 'R77-PREFLIGHT-PROBE path=%s md5=%s\n' "$PROBE" "$(md5sum "$PROBE" | awk '{print $1}')"
  printf 'R77-PREFLIGHT-PLAN measured_processes=10 faces=gemma-4-e4b,nemotron-e4b,qwen35-4b,llama32-3b arms=candidate,phi4-board-control processes_per_arm=2 reps_per_process=10 shape_gate=phi4_board_152.4-157.8_ms caps=2x300s\n'
  for process in 1 2; do print_command phi4-mini board "$process"; done
  for face in gemma-4-e4b nemotron-e4b qwen35-4b llama32-3b; do
    for process in 1 2; do print_command "$face" candidate "$process"; done
  done
}
if [ "${DRY:-0}" = "1" ]; then
  print_plan
  dry_count=0
  if [ "${R77_PREFLIGHT_EXECUTE:-0}" = "1" ]; then
    exec 9>"$HOME/gpu.lock.1"
    if ! flock -n 9; then
      echo 'R77-PREFLIGHT-ABORT gpu.lock.1 held by another job'
      exit 3
    fi
    for face in gemma-4-e4b nemotron-e4b qwen35-4b llama32-3b phi4-mini; do
      if [ "$face" = phi4-mini ]; then arm=board; else arm=candidate; fi
      resolve_arm "$face" "$arm"
      out="$A/dry-$face-$arm-raw"
      mkdir -p "$out"
      (
        cd "$repo" || exit 1
        PYTHONPATH="$pythonpath" R70_REPO="$repo" R70_EXPECTED_SO_MD5="$expected_md5" R70_BINARY_SOURCE="R77_${arm}_${version}" R70_REQUIRE_RESIDENCY="$require" R70_REPS=10 R70_OUTPUT_GATE=0 R72_G3_DRY_RUN=1 R72_G3_DRY_ALLOCATION_BYTES=117440512 timeout 90s "$V" "$PROBE" "$face" "$model" "$out" unprofiled
      ) >"$A/dry-$face-$arm-run.log" 2>&1
      rc=$?
      printf '%s\n' "$rc" >"$A/dry-$face-$arm-run.rc"
      printf 'R77-PREFLIGHT-DRY-DONE face=%s arm=%s rc=%s\n' "$face" "$arm" "$rc"
      if [ "$rc" -ne 0 ]; then
        printf 'R77-PREFLIGHT-DONE measured_processes=10 dry_processes=%s rc=%s\n' "$dry_count" "$rc"
        exit "$rc"
      fi
      dry_count=$((dry_count + 1))
    done
  fi
  printf 'R77-PREFLIGHT-DONE measured_processes=10 dry_processes=%s rc=0\n' "$dry_count"
  exit 0
fi
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then
  printf '%s\n' 'R77-ABORT gpu.lock.1 held by another job' | tee -a "$A/session.log"
  exit 3
fi
log() { printf '%s\n' "$*" | tee -a "$A/session.log"; }
session_start=$(date +%s)
log "R77-SESSION-START $(date -u +%Y-%m-%dT%H:%M:%SZ) cap=${CAP_S}s processes=10 reps=10"
log "R77-WHEEL board md5=$BOARD_MD5 version=$BOARD_VERSION candidate md5=$CANDIDATE_MD5 version=$CANDIDATE_VERSION"
log 'R77-PROBE shape_control_first fits_faces_candidate_only output_gate=disabled'
run_arm() {
  face=$1
  arm=$2
  process=$3
  if [ $(( $(date +%s) - session_start )) -ge "$CAP_S" ]; then
    log "R77-SESSION-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) gate_stop=1 reason=session_cap"
    exit 124
  fi
  resolve_arm "$face" "$arm"
  out="$A/$face-$arm-process$process-raw"
  mkdir -p "$out"
  started=$(date +%s)
  log "R77-ARM-START face=$face arm=$arm process=$process repo_head=$(git -C "$repo" rev-parse HEAD) wheel_md5=$expected_md5 wheel_version=$version"
  (
    cd "$repo" || exit 1
    PYTHONPATH="$pythonpath" R70_REPO="$repo" R70_EXPECTED_SO_MD5="$expected_md5" R70_BINARY_SOURCE="R77_${arm}_${version}" R70_REQUIRE_RESIDENCY="$require" R70_REPS=10 R70_OUTPUT_GATE=0 timeout "${ARM_TIMEOUT}s" "$V" "$PROBE" "$face" "$model" "$out" unprofiled
  ) >"$A/$face-$arm-process$process-run.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" >"$A/$face-$arm-process$process-run.rc"
  log "R77-ARM-DONE face=$face arm=$arm process=$process rc=$rc elapsed_s=$(( $(date +%s) - started ))"
  return 0
}
for process in 1 2; do run_arm phi4-mini board "$process"; done
"$V" "$ANALYZER" shape "$A" >"$A/shape-control.json" 2>&1
shape_rc=$?
if [ "$shape_rc" -ne 0 ]; then
  log "R77-SESSION-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) gate_stop=1 reason=SHAPE_NON_GRADED elapsed_s=$(( $(date +%s) - session_start ))"
  exit "$shape_rc"
fi
for face in gemma-4-e4b nemotron-e4b qwen35-4b llama32-3b; do
  for process in 1 2; do run_arm "$face" candidate "$process"; done
done
"$V" "$ANALYZER" full "$A" >"$A/r77-analyze.log" 2>&1
gate_rc=$?
log "R77-GATE-DONE rc=$gate_rc elapsed_s=$(( $(date +%s) - session_start ))"
log "R77-SESSION-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) gate_stop=$gate_rc elapsed_s=$(( $(date +%s) - session_start ))"
exit "$gate_rc"
