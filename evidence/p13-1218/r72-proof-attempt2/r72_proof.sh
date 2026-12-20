#!/bin/bash
set -u
A="${R72_PROOF_DIR:-$HOME/r72-proof-attempt1}"
V="$HOME/r62-attempt1/venv/bin/python"
PROBE="$A/r70_probe.py"
ANALYZER="$A/r72_proof_analyze.py"
BOARD_MD5=7f741814096164ab1883328c11882965
BOARD_VERSION=0.32.3.dev20261219+6312ad6c
CANDIDATE_MD5=6552c32444b5a7a4edced958511af1e9
CANDIDATE_VERSION=0.32.3.dev20261220+8f686719
CAP_S=2400
ARM_TIMEOUT=90
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
ulimit -c 0
mkdir -p "$A/board-python"
if [ ! -e "$A/board-python/mlx" ]; then ln -s "$HOME/r63-attempt4/board-mlx" "$A/board-python/mlx"; fi
if [ ! -e "$A/candidate-python" ]; then ln -s "$HOME/r72-attempt2/candidate-python" "$A/candidate-python"; fi
board_md5=$(md5sum "$A/board-python/mlx/lib/libmlx.so" | awk '{print $1}')
candidate_md5=$(md5sum "$A/candidate-python/mlx/lib/libmlx.so" | awk '{print $1}')
if [ "$board_md5" != "$BOARD_MD5" ] || [ "$candidate_md5" != "$CANDIDATE_MD5" ]; then
  printf '%s\n' "R72-PROOF-ABORT wheel mismatch board=$board_md5 candidate=$candidate_md5" | tee -a "$A/session.log"
  exit 4
fi
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then
  printf '%s\n' 'R72-PROOF-ABORT gpu.lock.1 held by another job' | tee -a "$A/session.log"
  exit 3
fi
log() { printf '%s\n' "$*" | tee -a "$A/session.log"; }
session_start=$(date +%s)
log "R72-PROOF-SESSION-START $(date -u +%Y-%m-%dT%H:%M:%SZ) cap=${CAP_S}s"
log "R72-PROOF-WHEEL board md5=$BOARD_MD5 version=$BOARD_VERSION candidate md5=$CANDIDATE_MD5 version=$CANDIDATE_VERSION"
run_arm() {
  arm=$1
  face=$2
  model=$3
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
  out="$A/$face-$arm-process1-raw"
  mkdir -p "$out"
  started=$(date +%s)
  log "R72-PROOF-ARM-START face=$face arm=$arm repo_head=$(git -C "$repo" rev-parse HEAD) wheel_md5=$expected_md5 wheel_version=$version"
  (
    cd "$repo" || exit 1
    PYTHONPATH="$pythonpath" R70_REPO="$repo" R70_EXPECTED_SO_MD5="$expected_md5" R70_BINARY_SOURCE="R72_PROOF_${arm}_${version}" R70_REQUIRE_RESIDENCY="$require" R70_REPS=10 R70_OUTPUT_GATE=1 timeout "${ARM_TIMEOUT}s" "$V" "$PROBE" "$face" "$model" "$out" unprofiled
  ) >"$A/$face-$arm-process1-run.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" >"$A/$face-$arm-process1-run.rc"
  log "R72-PROOF-ARM-DONE face=$face arm=$arm rc=$rc elapsed_s=$(( $(date +%s) - started ))"
  return 0
}
run_face() {
  face=$1
  model=$2
  started=$(date +%s)
  run_arm board "$face" "$model"
  run_arm candidate "$face" "$model"
  "$V" "$ANALYZER" "$A" "$face" >"$A/proof-$face.json" 2>&1
  rc=$?
  log "R72-PROOF-GATE-DONE face=$face rc=$rc elapsed_s=$(( $(date +%s) - started ))"
  if [ "$rc" -ne 0 ]; then
    log "R72-PROOF-SESSION-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) gate_stop=1 elapsed_s=$(( $(date +%s) - session_start ))"
    exit "$rc"
  fi
  log "R72-PROOF-GATE-PASS face=$face"
}
run_face phi4-mini "$HOME/models/Phi-4-mini-instruct-q8full"
run_face mistral-7b "$HOME/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5"
log "R72-PROOF-SESSION-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) gate_stop=0 g3=held elapsed_s=$(( $(date +%s) - session_start ))"
exit 0
