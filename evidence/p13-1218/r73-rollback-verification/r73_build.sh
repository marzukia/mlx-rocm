#!/bin/bash
set -u
W="$HOME/r47-onewheel-worktree"
V="$HOME/r62-attempt1/venv"
A="$HOME/r73-attempt1"
EXPECTED_MD5=7f741814096164ab1883328c11882965
CANDIDATE_HEAD=bda8aaff8763fd713223c5b2ef4b3ab98f4d6e03
export TMPDIR=/var/tmp
mkdir -p "$A"
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then
    echo 'R73-ABORT lock held' | tee -a "$A/session.log"
    exit 3
fi
log() { printf '%s\n' "$*" | tee -a "$A/session.log"; }
if test -n "$(git -C "$W" status --porcelain)"; then
    log 'R73-ABORT dirty worktree'
    exit 4
fi
git -C "$W" fetch origin gdn-fused >/dev/null
git -C "$W" merge --ff-only "$CANDIDATE_HEAD" >/dev/null || exit 5
if test "$(git -C "$W" rev-parse HEAD)" != "$CANDIDATE_HEAD"; then
    log 'R73-ABORT head mismatch'
    exit 6
fi
if test ! -d "$A/board-mlx"; then
    cp -a "$HOME/r63-attempt4/board-mlx" "$A/board-mlx"
fi
board_actual=$(md5sum "$A/board-mlx/lib/libmlx.so")
board_actual=${board_actual%% *}
if test "$board_actual" != "$EXPECTED_MD5"; then
    log "R73-ABORT board md5=$board_actual"
    exit 7
fi
log "R73-BOARD-MD5 $EXPECTED_MD5"
log "R73-BUILD-START $(date -u +%Y-%m-%dT%H:%M:%SZ) head=$CANDIDATE_HEAD"
(
    cd "$W" || exit 1
    CMAKE_ARGS='-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DMLX_BUILD_PYTHON_BINDINGS=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm' timeout 150s "$HOME/.local/bin/uv" pip install --python "$V/bin/python" --no-deps --reinstall --no-cache "$W"
) >"$A/candidate-build.log" 2>&1
rc=$?
log "R73-BUILD-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$rc"
if test "$rc" -ne 0; then
    exit "$rc"
fi
actual=$(md5sum "$V/lib/python3.14/site-packages/mlx/lib/libmlx.so")
actual=${actual%% *}
log "R73-WHEEL-MD5 $actual"
if test "$actual" != "$EXPECTED_MD5"; then
    log 'R73-ABORT-WHEEL-MISMATCH no wall may be read'
    exit 8
fi
cp -a "$V/lib/python3.14/site-packages/mlx" "$A/candidate-mlx"
log 'R73-BUILD-PREPARATION-DONE'
