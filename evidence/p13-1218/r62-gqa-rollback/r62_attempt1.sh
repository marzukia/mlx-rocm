#!/bin/bash
set -u
HOME=$HOME
ATTEMPT="$HOME/r62-attempt1"
WORK="$HOME/r20-cpp-build-6312ad6"
VENV="$ATTEMPT/venv"
UV="$HOME/.local/bin/uv"
BOARD=6312ad6caa61cd0ac3103a50b44f91c49a9c48e5
CANDIDATE=bac9bd08251b498d3cfe95b31ceeb46b381dd28d
REQUIRED_BOARD_MD5=7f741814096164ab1883328c11882965
CMAKE_ARGS='-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DMLX_BUILD_PYTHON_BINDINGS=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm'
export TMPDIR=/var/tmp
unset PYTHONPATH
mkdir -p "$ATTEMPT"
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then
  printf '%s\n' 'R62-ABORT gpu.lock.1 held by another job' | tee -a "$ATTEMPT/session.log"
  exit 3
fi
log() { printf '%s\n' "$*" | tee -a "$ATTEMPT/session.log"; }
log "R62-SESSION-START $(date -u +%Y-%m-%dT%H:%M:%SZ)"
log 'R62-ATTEMPT 1'
log 'R62-INSTRUMENT dynamic nm counter offsets; paired rollback gate'
log 'R62-BUDGET 2 builds x 60 s + 2 runs x 15 s'
log "R62-LOCK gpu.lock.1 acquired"
log "R62-VENV $VENV"
if test -n "$(git -C "$WORK" status --porcelain)"; then
  log 'R62-ABORT worktree not clean'
  exit 4
fi
git -C "$WORK" diff --quiet "$BOARD" "$CANDIDATE" -- harness
log "R62-HARNESS-DIFF-RC $?"
if ! git -C "$WORK" checkout --detach "$BOARD" >"$ATTEMPT/checkout-board.log" 2>&1; then
  log 'R62-ABORT board checkout failed'
  exit 5
fi
log "R62-BOARD-CHECKOUT $(git -C "$WORK" rev-parse HEAD)"
build_install() {
  local label="$1"
  local logfile="$ATTEMPT/$label-build.log"
  local rc so md5 smoke_rc
  log "R62-$label-BUILD-START $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  (
    cd "$WORK" || exit 1
    PYTHONPATH="$ATTEMPT" CMAKE_ARGS="$CMAKE_ARGS" timeout 60s "$UV" pip install --python "$VENV/bin/python" --no-deps --reinstall --no-cache "$WORK"
  ) >"$logfile" 2>&1
  rc=$?
  log "R62-$label-BUILD-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$rc"
  if test "$rc" -ne 0; then
    return "$rc"
  fi
  so="$VENV/lib/python3.14/site-packages/mlx/lib/libmlx.so"
  md5sum "$so" >"$ATTEMPT/$label.so.md5"
  cat "$ATTEMPT/$label.so.md5" | tee -a "$ATTEMPT/session.log"
  PYTHONPATH="$ATTEMPT" "$VENV/bin/python" -c 'import importlib.metadata as m; print("wheel version:", m.version("mlx"))' >>"$logfile" 2>&1
  timeout 60s "$VENV/bin/python" -c 'import mlx.core as mx; x=mx.array([1,2,3]); y=x+x; mx.eval(y); print("kernel ok, sum:", y.sum().item())' >>"$logfile" 2>&1
  smoke_rc=$?
  log "R62-$label-SMOKE-DONE rc=$smoke_rc"
  return "$smoke_rc"
}
run_probe() {
  local label="$1" expected="$2" source="$3" engine="$4"
  local out="$ATTEMPT/$label-raw" rc
  mkdir -p "$out"
  log "R62-$label-RUN-START $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  (
    cd "$WORK" || exit 1
    R54_REPO="$WORK" R54_WALL_GATE_MODE=record_only R62_EXPECTED_SO_MD5="$expected" R62_BINARY_SOURCE="$source" R62_ENGINE_CHANGE="$engine" timeout 15s "$VENV/bin/python" "$ATTEMPT/r62_probe.py" phi4-mini "$HOME/models/Phi-4-mini-instruct-q8full" "$out" unprofiled
  ) >"$ATTEMPT/$label-run.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" >"$ATTEMPT/$label-run.rc"
  log "R62-$label-RUN-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$rc"
  return "$rc"
}
build_install board || { log "R62-ABORT board build/install rc=$?"; exit 6; }
board_md5=$(awk '{print $1}' "$ATTEMPT/board.so.md5")
if test "$board_md5" != "$REQUIRED_BOARD_MD5"; then
  log "R62-ABORT BOARD_MD5_MISMATCH actual=$board_md5 required=$REQUIRED_BOARD_MD5"
  exit 7
fi
run_probe control "$REQUIRED_BOARD_MD5" "$BOARD" NONE || { log "R62-ABORT control run rc=$?"; exit 8; }
if ! git -C "$WORK" checkout --detach "$CANDIDATE" >"$ATTEMPT/checkout-candidate.log" 2>&1; then
  log 'R62-ABORT candidate checkout failed'
  exit 9
fi
log "R62-CANDIDATE-CHECKOUT $(git -C "$WORK" rev-parse HEAD)"
build_install candidate || { log "R62-ABORT candidate build/install rc=$?"; exit 10; }
candidate_md5=$(awk '{print $1}' "$ATTEMPT/candidate.so.md5")
if test "$candidate_md5" = "$REQUIRED_BOARD_MD5"; then
  log 'R62-ABORT CANDIDATE_MD5_UNCHANGED'
  exit 11
fi
if test "$candidate_md5" = "7c026e2057b4f1c858abfb54aa34cf60"; then
  log 'R62-ABORT CANDIDATE_MD5_UNCHANGED_FROM_R60'
  exit 11
fi
run_probe candidate "$candidate_md5" "$CANDIDATE" R62_GQA_ROLLBACK || { log "R62-ABORT candidate run rc=$?"; exit 12; }
log "R62-SESSION-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=0"
exit 0
