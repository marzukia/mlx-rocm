#!/bin/bash
set -u
W="$HOME/r47-onewheel-worktree"
V="$HOME/r62-attempt1/venv"
A="$HOME/r71-attempt1"
BOARD_MD5=713b00eb9bbe47ce109dfdc7c7b0a7d4
CANDIDATE_HEAD=0416c5a7668481bd4f44200de7452596abf1ef56
export TMPDIR=/var/tmp
mkdir -p "$A"
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then
    echo 'R71-ABORT lock held' | tee -a "$A/session.log"
    exit 3
fi
log() { printf '%s\n' "$*" | tee -a "$A/session.log"; }
if test -n "$(git -C "$W" status --porcelain)"; then
    log 'R71-ABORT dirty worktree'
    exit 4
fi
git -C "$W" fetch origin gdn-fused >/dev/null
git -C "$W" merge --ff-only "$CANDIDATE_HEAD" >/dev/null || exit 5
if test "$(git -C "$W" rev-parse HEAD)" != "$CANDIDATE_HEAD"; then
    log 'R71-ABORT head mismatch'
    exit 6
fi
actual=$(md5sum "$V/lib/python3.14/site-packages/mlx/lib/libmlx.so")
actual=${actual%% *}
if test "$actual" != "$BOARD_MD5"; then
    log "R71-ABORT board md5=$actual"
    exit 7
fi
if test ! -d "$A/board-mlx"; then
    cp -a "$V/lib/python3.14/site-packages/mlx" "$A/board-mlx"
fi
log "R71-BOARD-MD5 $BOARD_MD5"
log "R71-BUILD-START $(date -u +%Y-%m-%dT%H:%M:%SZ) head=$CANDIDATE_HEAD"
(
    cd "$W" || exit 1
    CMAKE_ARGS='-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DMLX_BUILD_PYTHON_BINDINGS=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm' timeout 150s "$HOME/.local/bin/uv" pip install --python "$V/bin/python" --no-deps --reinstall --no-cache "$W"
) >"$A/candidate-build.log" 2>&1
rc=$?
log "R71-BUILD-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$rc"
if test "$rc" -ne 0; then
    exit "$rc"
fi
md5sum "$V/lib/python3.14/site-packages/mlx/lib/libmlx.so" | tee "$A/candidate.so.md5" | tee -a "$A/session.log"
cp -a "$V/lib/python3.14/site-packages/mlx" "$A/candidate-mlx"
log 'R71-BUILD-PREPARATION-DONE'
