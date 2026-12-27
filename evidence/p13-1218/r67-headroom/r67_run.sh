#!/bin/bash
set -u
ATTEMPT="$HOME/${R67_ATTEMPT_DIR:-r67-attempt2}"
WORK="$HOME/r47-onewheel-worktree"
VENV="$HOME/r62-attempt1/venv"
SITE="$VENV/lib/python3.14/site-packages"
CANDIDATE_PKG="$ATTEMPT/candidate-mlx"
BOARD_PKG="$HOME/r63-attempt4/board-mlx"
CANDIDATE_MD5="${R67_CANDIDATE_MD5:-02c34441603f26f3571a1cbf6cb34b91}"
BOARD_MD5=7f741814096164ab1883328c11882965
CANDIDATE_SOURCE=48ce3df12baf6f7297cba79c423dabc381544b49
BOARD_SOURCE=6312ad6caa61cd0ac3103a50b44f91c49a9c48e5
MISTRAL_MODEL="$HOME/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5"
PHI4_MODEL="$HOME/models/Phi-4-mini-instruct-q8full"
export TMPDIR=/var/tmp
unset PYTHONPATH MLX_ROCM_DEQUANT_CACHE_DEBUG
mkdir -p "$ATTEMPT"
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then
  printf '%s\n' 'R67-ABORT gpu.lock.1 held by another job' | tee -a "$ATTEMPT/session.log"
  exit 3
fi
log() { printf '%s\n' "$*" | tee -a "$ATTEMPT/session.log"; }
log "R67-PAIRED-SESSION-START $(date -u +%Y-%m-%dT%H:%M:%SZ)"
log "R67-CANDIDATE-MD5 $CANDIDATE_MD5"
log "R67-BOARD-MD5 $BOARD_MD5"
if test "$(md5sum "$CANDIDATE_PKG/lib/libmlx.so" | awk '{print $1}')" != "$CANDIDATE_MD5"; then
  log 'R67-ABORT candidate package md5 mismatch'
  exit 4
fi
if test "$(md5sum "$BOARD_PKG/lib/libmlx.so" | awk '{print $1}')" != "$BOARD_MD5"; then
  log 'R67-ABORT board package md5 mismatch'
  exit 5
fi
use_package() {
  rm -rf "$SITE/mlx"
  cp -a "$1" "$SITE/mlx"
}
run_arm() {
  local face="$1" arm="$2" process="$3" model="$4" package="$5" expected="$6" source="$7" engine="$8" reps="$9" output_gate="${10}" require="${11}"
  local out="$ATTEMPT/$face-$arm-process$process-raw" rc
  mkdir -p "$out"
  use_package "$package"
  log "R67-$face-$arm-PROCESS$process-START $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  (
    cd "$WORK" || exit 1
    R67_REPO="$WORK" R67_EXPECTED_SO_MD5="$expected" R67_BINARY_SOURCE="$source" R67_ENGINE_CHANGE="$engine" R67_REQUIRE_RESIDENCY="$require" R67_REPS="$reps" R67_OUTPUT_GATE="$output_gate" timeout 120s "$VENV/bin/python" "$HOME/r67_probe.py" "$face" "$model" "$out" unprofiled
  ) >"$ATTEMPT/$face-$arm-process$process-run.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" >"$ATTEMPT/$face-$arm-process$process-run.rc"
  log "R67-$face-$arm-PROCESS$process-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$rc"
  return 0
}
for process in 1 2; do
  run_arm mistral-7b candidate "$process" "$MISTRAL_MODEL" "$CANDIDATE_PKG" "$CANDIDATE_MD5" "$CANDIDATE_SOURCE" R67_1GiB_HEADROOM 10 0 1
done
for process in 1 2; do
  run_arm mistral-7b board "$process" "$MISTRAL_MODEL" "$BOARD_PKG" "$BOARD_MD5" "$BOARD_SOURCE" BOARD_CONTROL 10 0 0
done
run_arm mistral-7b candidate-output 1 "$MISTRAL_MODEL" "$CANDIDATE_PKG" "$CANDIDATE_MD5" "$CANDIDATE_SOURCE" R67_LOGITS_GATE 1 1 1
run_arm mistral-7b board-output 1 "$MISTRAL_MODEL" "$BOARD_PKG" "$BOARD_MD5" "$BOARD_SOURCE" BOARD_LOGITS_CONTROL 1 1 0
for process in 1 2; do
  run_arm phi4-mini candidate "$process" "$PHI4_MODEL" "$CANDIDATE_PKG" "$CANDIDATE_MD5" "$CANDIDATE_SOURCE" R67_PHI4_HEADROOM 10 0 1
done
for process in 1 2; do
  run_arm phi4-mini board "$process" "$PHI4_MODEL" "$BOARD_PKG" "$BOARD_MD5" "$BOARD_SOURCE" BOARD_PHI4_CONTROL 10 0 0
done
log "R67-PAIRED-SESSION-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit 0
