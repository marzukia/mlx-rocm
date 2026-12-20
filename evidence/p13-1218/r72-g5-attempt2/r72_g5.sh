#!/bin/bash
set -u
A="${R72_G5_DIR:-$HOME/r72-g5-attempt1}"
if [ "${DRY:-0}" = "1" ]; then
  R72_G5_PREFLIGHT_EXECUTE="${R72_G5_PREFLIGHT_EXECUTE:-1}" bash "$A/r72_g5_preflight.sh"
  exit $?
fi
V="$HOME/r62-attempt1/venv/bin/python"
PROBE="$A/r70_probe.py"
PAIR_ANALYZER="$A/r72_g5_pair_analyze.py"
ANALYZER="$A/r72_g5_analyze.py"
BOARD_MD5=7f741814096164ab1883328c11882965
BOARD_VERSION=0.32.3.dev20261219+6312ad6c
BOARD_HEAD=6312ad6caa61cd0ac3103a50b44f91c49a9c48e5
CANDIDATE_MD5=6552c32444b5a7a4edced958511af1e9
CANDIDATE_VERSION=0.32.3.dev20261220+8f686719
CANDIDATE_HEAD=8f68671939cc51b19cc868ba5c9e446c1154cfc8
MISTRAL_MODEL="$HOME/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5"
LLAMA31_MODEL="$HOME/.cache/huggingface/hub/models--mlx-community--Llama-3.1-8B-Instruct-4bit/snapshots/90215b22ec18e72f623dde2ea7af4097025160e2"
PHI4_MODEL="$HOME/models/Phi-4-mini-instruct-q8full"
CAP_S=420
ARM_TIMEOUT=90
PROCESSES=2
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
ulimit -c 0
mkdir -p "$A/board-python"
if [ ! -e "$A/board-python/mlx" ]; then ln -s "$HOME/r63-attempt4/board-mlx" "$A/board-python/mlx"; fi
if [ ! -e "$A/candidate-python" ]; then ln -s "$HOME/r72-attempt2/candidate-python" "$A/candidate-python"; fi
board_md5=$(md5sum "$A/board-python/mlx/lib/libmlx.so" | awk '{print $1}')
candidate_md5=$(md5sum "$A/candidate-python/mlx/lib/libmlx.so" | awk '{print $1}')
if [ "$board_md5" != "$BOARD_MD5" ] || [ "$candidate_md5" != "$CANDIDATE_MD5" ]; then
  printf '%s\n' "R72-G5-ABORT wheel mismatch board=$board_md5 candidate=$candidate_md5" | tee -a "$A/session.log"
  exit 4
fi
if [ "$(git -C "$HOME/r73b-board-6312ad6" rev-parse HEAD)" != "$BOARD_HEAD" ] || [ "$(git -C "$HOME/r72-packed-read-v2" rev-parse HEAD)" != "$CANDIDATE_HEAD" ]; then
  printf '%s\n' 'R72-G5-ABORT repo head mismatch' | tee -a "$A/session.log"
  exit 5
fi
if [ -n "$(git -C "$HOME/r73b-board-6312ad6" status --porcelain)" ] || [ -n "$(git -C "$HOME/r72-packed-read-v2" status --porcelain)" ]; then
  printf '%s\n' 'R72-G5-ABORT source worktree not clean' | tee -a "$A/session.log"
  exit 6
fi
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then
  printf '%s\n' 'R72-G5-ABORT gpu.lock.1 held by another job' | tee -a "$A/session.log"
  exit 3
fi
log() { printf '%s\n' "$*" | tee -a "$A/session.log"; }
session_start=$(date +%s)
log "R72-G5-SESSION-START $(date -u +%Y-%m-%dT%H:%M:%SZ) cap=${CAP_S}s processes=$PROCESSES reps=10"
log "R72-G5-WHEEL board md5=$BOARD_MD5 version=$BOARD_VERSION candidate md5=$CANDIDATE_MD5 version=$CANDIDATE_VERSION"
log 'R72-G5-PROBE identity_after_timed_reps shape_gate=phi4_board_152.4-157.8_ms_scatter_le_5.5 wall_gate=pooled_median'
CANDIDATE_DEATH=0
run_arm() {
  face=$1
  arm=$2
  model=$3
  process=$4
  if [ $(( $(date +%s) - session_start )) -ge "$CAP_S" ]; then
    log "R72-G5-SESSION-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) gate_stop=1 reason=session_cap"
    exit 124
  fi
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
  out="$A/$face-$arm-process$process-raw"
  mkdir -p "$out"
  started=$(date +%s)
  log "R72-G5-ARM-START face=$face arm=$arm process=$process repo_head=$(git -C "$repo" rev-parse HEAD) wheel_md5=$expected_md5 wheel_version=$version"
  (
    cd "$repo" || exit 1
    PYTHONPATH="$pythonpath" R70_REPO="$repo" R70_EXPECTED_SO_MD5="$expected_md5" R70_BINARY_SOURCE="R72_G5_${arm}_${version}" R70_REQUIRE_RESIDENCY="$require" R70_REPS=10 R70_OUTPUT_GATE=1 timeout "${ARM_TIMEOUT}s" "$V" "$PROBE" "$face" "$model" "$out" unprofiled
  ) >"$A/$face-$arm-process$process-run.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" >"$A/$face-$arm-process$process-run.rc"
  log "R72-G5-ARM-DONE face=$face arm=$arm process=$process rc=$rc elapsed_s=$(( $(date +%s) - started ))"
  if [ "$arm" = candidate ] && [ "$rc" -ne 0 ] && grep -Eq 'malloc|Unable to allocate|HBM full' "$A/$face-$arm-process$process-run.log"; then
    CANDIDATE_DEATH=1
  fi
  return 0
}
declare -A COMPLETE_PAIRS
COMPLETE_PAIRS[mistral-7b]=0
COMPLETE_PAIRS[llama31-8b]=0
COMPLETE_PAIRS[phi4-mini]=0
for process in 1 2; do
  for face in mistral-7b llama31-8b phi4-mini; do
    case "$face" in
      mistral-7b) model="$MISTRAL_MODEL" ;;
      llama31-8b) model="$LLAMA31_MODEL" ;;
      phi4-mini) model="$PHI4_MODEL" ;;
    esac
    run_arm "$face" board "$model" "$process"
    run_arm "$face" candidate "$model" "$process"
    "$V" "$PAIR_ANALYZER" PAIR "$A" "$face" "$process" >"$A/pair-check-$face-process$process.json" 2>&1
    pair_rc=$?
    log "R72-G5-PAIR-DONE face=$face process=$process rc=$pair_rc"
    if [ "$CANDIDATE_DEATH" -eq 1 ]; then
      log "R72-G5-SESSION-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) gate_stop=1 reason=CANDIDATE_DEATH elapsed_s=$(( $(date +%s) - session_start ))"
      exit 1
    fi
    pair_status=$("$V" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status", ""))' "$A/pair-check-$face-process$process.json")
    if [ "$pair_rc" -eq 0 ]; then
      COMPLETE_PAIRS[$face]=$(( ${COMPLETE_PAIRS[$face]} + 1 ))
      continue
    fi
    if [ "$pair_rc" -eq 3 ] && [ "$pair_status" = "NO_BOARD_BASELINE" ] && [ "${COMPLETE_PAIRS[$face]}" -ge 1 ]; then
      log "R72-G5-PAIR-SKIP face=$face process=$process reason=NO_BASELINE complete_pairs=${COMPLETE_PAIRS[$face]}"
      continue
    fi
    reason=G1_extended
    if [ "$pair_rc" -eq 3 ]; then reason=$pair_status; fi
    log "R72-G5-SESSION-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) gate_stop=1 reason=$reason elapsed_s=$(( $(date +%s) - session_start ))"
    exit "$pair_rc"
  done
done
"$V" "$ANALYZER" "$A" >"$A/g5-results.json" 2>&1
gate_rc=$?
log "R72-G5-GATE-DONE rc=$gate_rc elapsed_s=$(( $(date +%s) - session_start ))"
log "R72-G5-SESSION-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) gate_stop=$gate_rc elapsed_s=$(( $(date +%s) - session_start ))"
exit "$gate_rc"
