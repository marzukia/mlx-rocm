#!/bin/bash
set -u
A="${R75_ATTEMPT_DIR:-$HOME/r75-confirm-attempt1}"
V="$HOME/r62-attempt1/venv/bin/python"
PROBE="$A/r75_probe.py"
BOARD_MD5=7f741814096164ab1883328c11882965
BOARD_VERSION=0.32.3.dev20261219+6312ad6c
CAP_S=120
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 MLX_ROCM_MALLOC_DEBUG=1
unset PYTHONPATH
ulimit -c 0
mkdir -p "$A/board-python"
if test ! -e "$A/board-python/mlx"; then ln -s "$HOME/r63-attempt4/board-mlx" "$A/board-python/mlx"; fi
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then
    printf '%s\n' 'R75-ABORT gpu.lock.1 held by another job' | tee -a "$A/session.log"
    exit 3
fi
log() { printf '%s\n' "$*" | tee -a "$A/session.log"; }
log "R75-CONFIRM-START $(date -u +%Y-%m-%dT%H:%M:%SZ) attempts=1 cap=${CAP_S}s"
log "R75-CONFIRM-WHEEL board md5=$BOARD_MD5 version=$BOARD_VERSION"
out="$A/mistral-7b-board-process1-raw"
mkdir -p "$out"
(
    cd "$HOME/r73b-board-6312ad6" || exit 1
    PYTHONPATH="$A/board-python" R70_REPO="$HOME/r73b-board-6312ad6" R70_EXPECTED_SO_MD5="$BOARD_MD5" R70_BINARY_SOURCE="R75_board_${BOARD_VERSION}" R70_REQUIRE_RESIDENCY=0 R70_REPS=2 R70_OUTPUT_GATE=1 timeout "${CAP_S}s" "$V" "$PROBE" mistral-7b "$HOME/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5" "$out" unprofiled
) >"$A/mistral-7b-board-process1-run.log" 2>&1
rc=$?
printf '%s\n' "$rc" >"$A/mistral-7b-board-process1-run.rc"
log "R75-CONFIRM-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$rc"
exit "$rc"
