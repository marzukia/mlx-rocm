#!/bin/bash
set -u
HOME=$HOME
ATTEMPT="$HOME/r63-attempt4"
WORK="$HOME/r20-cpp-build-6312ad6"
VENV="$HOME/r62-attempt1/venv"
SITE="$VENV/lib/python3.14/site-packages"
BOARD=6312ad6caa61cd0ac3103a50b44f91c49a9c48e5
ROLLBACK=bac9bd08251b498d3cfe95b31ceeb46b381dd28d
BRANCH=360010b5f59e06e830a09d402636a7f901761c22
REQUIRED_BOARD_MD5=7f741814096164ab1883328c11882965
REQUIRED_ROLLBACK_MD5=8392e252258ddd83b361e4051a3d833d
MISTRAL_MODEL="$HOME/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5"
export TMPDIR=/var/tmp
unset PYTHONPATH
mkdir -p "$ATTEMPT"
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then
  printf '%s\n' 'R63-ABORT gpu.lock.1 held by another job' | tee -a "$ATTEMPT/session.log"
  exit 3
fi
log() { printf '%s\n' "$*" | tee -a "$ATTEMPT/session.log"; }
log "R63-SESSION-START $(date -u +%Y-%m-%dT%H:%M:%SZ)"
log 'R63-ATTEMPT 4'
log 'R63-CAP 4 attempts x 90 s'
log 'R63-SCOPE final mistral attempt with process-start cache clear'
log "R63-LOCK gpu.lock.1 acquired"
log "R63-VENV $VENV"
log "R63-BRANCH $BRANCH"
if test -n "$(git -C "$WORK" status --porcelain)"; then
  log 'R63-ABORT worktree not clean'
  exit 4
fi
board_snapshot_md5=$(md5sum "$ATTEMPT/board-mlx/lib/libmlx.so" | awk '{print $1}')
rollback_snapshot_md5=$(md5sum "$ATTEMPT/rollback-mlx/lib/libmlx.so" | awk '{print $1}')
if test "$board_snapshot_md5" != "$REQUIRED_BOARD_MD5" || test "$rollback_snapshot_md5" != "$REQUIRED_ROLLBACK_MD5"; then
  log 'R63-ABORT PACKAGE_SNAPSHOT_MD5_MISMATCH'
  exit 5
fi
log "R63-PACKAGE-SNAPSHOTS board=$board_snapshot_md5 rollback=$rollback_snapshot_md5"
use_package() {
  local binary="$1"
  rm -rf "$SITE/mlx"
  cp -a "$ATTEMPT/$binary-mlx" "$SITE/mlx"
  md5sum "$SITE/mlx/lib/libmlx.so" | tee -a "$ATTEMPT/session.log"
}
run_arm() {
  local binary="$2" process="$3" expected="$4" source="$5" engine="$6"
  local out rc
  out="$ATTEMPT/mistral-7b-$binary-process$process-raw"
  mkdir -p "$out"
  log "R63-mistral-7b-$binary-PROCESS$process-RUN-START $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  (
    cd "$WORK" || exit 1
    R54_REPO="$WORK" R54_WALL_GATE_MODE=record_only R63_EXPECTED_SO_MD5="$expected" R63_BINARY_SOURCE="$source" R63_ENGINE_CHANGE="$engine" timeout 90s "$VENV/bin/python" "$ATTEMPT/r63_probe.py" mistral-7b "$MISTRAL_MODEL" "$out" unprofiled
  ) >"$ATTEMPT/mistral-7b-$binary-process$process-run.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" >"$ATTEMPT/mistral-7b-$binary-process$process-run.rc"
  log "R63-mistral-7b-$binary-PROCESS$process-RUN-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$rc"
  return "$rc"
}
for binary in board rollback; do
  use_package "$binary"
  if test "$binary" = board; then
    expected="$REQUIRED_BOARD_MD5"
    source="$BOARD"
    engine=BOARD_CONTROL
  else
    expected="$REQUIRED_ROLLBACK_MD5"
    source="$ROLLBACK"
    engine=R63_ROLLBACK
  fi
  for process in 1 2; do
    run_arm mistral-7b "$binary" "$process" "$expected" "$source" "$engine"
    rc=$?
    log "R63-CONTINUE mistral-7b-$binary-process$process rc=$rc"
    sleep 1
  done
done
log "R63-SESSION-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=0"
exit 0
