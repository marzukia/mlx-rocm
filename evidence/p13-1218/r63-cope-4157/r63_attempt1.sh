#!/bin/bash
set -u
HOME=$HOME
ATTEMPT="$HOME/r63-attempt1"
WORK="$HOME/r20-cpp-build-6312ad6"
VENV="$HOME/r62-attempt1/venv"
SITE="$VENV/lib/python3.14/site-packages"
BOARD_VENV="$HOME/.venvs/mlx-rocm-r59-board-r20-date2-6312ad6"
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
log 'R63-ATTEMPT 1'
log 'R63-CAP 4 attempts x 90 s'
log "R63-LOCK gpu.lock.1 acquired"
log "R63-VENV $VENV"
log "R63-BRANCH $BRANCH"
if test -n "$(git -C "$WORK" status --porcelain)"; then
  log 'R63-ABORT worktree not clean'
  exit 4
fi
git -C "$WORK" diff --quiet "$BOARD" "$BRANCH" -- harness
log "R63-HARNESS-DIFF-RC $?"
SO="$SITE/mlx/lib/libmlx.so"
if test ! -f "$SO"; then
  log 'R63-ABORT R62_VENV_MISSING'
  exit 5
fi
rollback_md5=$(md5sum "$SO" | awk '{print $1}')
if test "$rollback_md5" != "$REQUIRED_ROLLBACK_MD5"; then
  log "R63-ABORT R62_VENV_MD5_MISMATCH actual=$rollback_md5"
  exit 6
fi
log "R63-REUSE_R62_VENV rollback_md5=$rollback_md5"
rm -rf "$ATTEMPT/board-mlx" "$ATTEMPT/rollback-mlx"
cp -a "$BOARD_VENV/lib/python3.14/site-packages/mlx" "$ATTEMPT/board-mlx"
cp -a "$SITE/mlx" "$ATTEMPT/rollback-mlx"
board_snapshot_md5=$(md5sum "$ATTEMPT/board-mlx/lib/libmlx.so" | awk '{print $1}')
rollback_snapshot_md5=$(md5sum "$ATTEMPT/rollback-mlx/lib/libmlx.so" | awk '{print $1}')
if test "$board_snapshot_md5" != "$REQUIRED_BOARD_MD5" || test "$rollback_snapshot_md5" != "$REQUIRED_ROLLBACK_MD5"; then
  log 'R63-ABORT PACKAGE_SNAPSHOT_MD5_MISMATCH'
  exit 7
fi
log "R63-PACKAGE-SNAPSHOTS board=$board_snapshot_md5 rollback=$rollback_snapshot_md5"
use_package() {
  local binary="$1"
  rm -rf "$SITE/mlx"
  cp -a "$ATTEMPT/$binary-mlx" "$SITE/mlx"
  md5sum "$SITE/mlx/lib/libmlx.so" | tee -a "$ATTEMPT/session.log"
}
run_arm() {
  local face="$1" binary="$2" process="$3" expected="$4" source="$5" engine="$6"
  local model out rc
  if test "$face" = phi4-mini; then
    model="$HOME/models/Phi-4-mini-instruct-q8full"
  else
    model="$MISTRAL_MODEL"
  fi
  out="$ATTEMPT/$face-$binary-process$process-raw"
  mkdir -p "$out"
  log "R63-$face-$binary-PROCESS$process-RUN-START $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  (
    cd "$WORK" || exit 1
    R54_REPO="$WORK" R54_WALL_GATE_MODE=record_only R63_EXPECTED_SO_MD5="$expected" R63_BINARY_SOURCE="$source" R63_ENGINE_CHANGE="$engine" timeout 90s "$VENV/bin/python" "$ATTEMPT/r63_probe.py" "$face" "$model" "$out" unprofiled
  ) >"$ATTEMPT/$face-$binary-process$process-run.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" >"$ATTEMPT/$face-$binary-process$process-run.rc"
  log "R63-$face-$binary-PROCESS$process-RUN-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$rc"
  return "$rc"
}
for face in phi4-mini mistral-7b; do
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
      run_arm "$face" "$binary" "$process" "$expected" "$source" "$engine" || { log "R63-ABORT $face-$binary-process$process rc=$?"; exit 8; }
    done
  done
done
log "R63-SESSION-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=0"
exit 0
