#!/bin/bash
set -u
ATTEMPT="$HOME/${R68_ATTEMPT_DIR:-r68-attempt1}"
WORK="$HOME/r47-onewheel-worktree"
VENV="$HOME/r62-attempt1/venv"
UV="$HOME/.local/bin/uv"
CANDIDATE="${R68_CANDIDATE:-7e44aa2aaff8de37bdb719df970d0c74ee9a9bd0}"
export TMPDIR=/var/tmp
unset PYTHONPATH
mkdir -p "$ATTEMPT"
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then
  printf '%s\n' 'R68-ABORT gpu.lock.1 held by another job' | tee -a "$ATTEMPT/session.log"
  exit 3
fi
log() { printf '%s\n' "$*" | tee -a "$ATTEMPT/session.log"; }
log "R68-SESSION-START $(date -u +%Y-%m-%dT%H:%M:%SZ)"
log 'R68-BUILD-PREPARATION'
log "R68-CANDIDATE $CANDIDATE"
if test -n "$(git -C "$WORK" status --porcelain)"; then
  log 'R68-ABORT worktree not clean'
  exit 4
fi
if test "$(git -C "$WORK" rev-parse HEAD)" != "$CANDIDATE"; then
  log 'R68-ABORT candidate head mismatch'
  exit 5
fi
log "R68-BUILD-START $(date -u +%Y-%m-%dT%H:%M:%SZ)"
(
  cd "$WORK" || exit 1
  CMAKE_ARGS='-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DMLX_BUILD_PYTHON_BINDINGS=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm' timeout 120s "$UV" pip install --python "$VENV/bin/python" --no-deps --reinstall --no-cache "$WORK"
) >"$ATTEMPT/candidate-build.log" 2>&1
rc=$?
log "R68-BUILD-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$rc"
if test "$rc" -ne 0; then
  exit "$rc"
fi
so="$VENV/lib/python3.14/site-packages/mlx/lib/libmlx.so"
md5sum "$so" | tee "$ATTEMPT/candidate.so.md5" | tee -a "$ATTEMPT/session.log"
cp -a "$VENV/lib/python3.14/site-packages/mlx" "$ATTEMPT/candidate-mlx"
timeout 30s "$VENV/bin/python" -c 'import mlx.core as mx; x=mx.array([1,2,3]); y=x+x; mx.eval(y); print("R68-SMOKE", y.sum().item())' >>"$ATTEMPT/candidate-build.log" 2>&1
rc=$?
log "R68-SMOKE-DONE rc=$rc"
nm -C "$so" | grep 'dequant_cache_counters\|dequant_cached_bytes\|dequant_cache_effective_cap' >"$ATTEMPT/candidate-counters.txt" || true
log "R68-BUILD-PREPARATION-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit "$rc"
