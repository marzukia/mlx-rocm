#!/bin/bash
set -u
W="$HOME/r74-candidate-854b80b"
A="${R74_ATTEMPT_DIR:-$HOME/r74-round5-attempt1}"
UV="$HOME/.local/bin/uv"
BASE_PYTHON="$HOME/r62-attempt1/venv/bin/python"
V="${R74_VENV:-$A/venv}"
ATTEMPT="${R74_ATTEMPT:-1}"
EXPECTED_HEAD=9d7c19ed46f1b28ded3347c947fb9daeb1a9878c
export TMPDIR=/var/tmp
mkdir -p "$A"
log() { printf '%s\n' "$*" | tee -a "$A/session.log"; }
if test -n "$(git -C "$W" status --porcelain)"; then
    log 'R74-ABORT candidate worktree not clean'
    exit 4
fi
actual_head=$(git -C "$W" rev-parse HEAD)
if test "$actual_head" != "$EXPECTED_HEAD"; then
    log "R74-ABORT head mismatch actual=$actual_head"
    exit 5
fi
if test ! -x "$V/bin/python"; then
    "$UV" venv --python "$BASE_PYTHON" "$V" >"$A/venv.log" 2>&1 || exit 6
fi
log "R74-CPU-BUILD-START $(date -u +%Y-%m-%dT%H:%M:%SZ) head=$EXPECTED_HEAD attempt=$ATTEMPT"
(
    cd "$W" || exit 1
    CMAKE_ARGS='-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DMLX_BUILD_PYTHON_BINDINGS=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm' timeout 300s "$UV" pip install --python "$V/bin/python" --no-deps --reinstall --no-cache "$W"
) >"$A/candidate-build.log" 2>&1
rc=$?
log "R74-CPU-BUILD-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$rc"
if test "$rc" -ne 0; then exit "$rc"; fi
so="$V/lib/python3.14/site-packages/mlx/lib/libmlx.so"
if ! version=$("$V/bin/python" -c 'import importlib.metadata; print(importlib.metadata.version("mlx"))'); then
    log 'R74-ABORT cannot read wheel version'
    exit 7
fi
wheel_md5=$(md5sum "$so" | awk '{print $1}')
printf '%s\n' "$version" >"$A/wheel.version"
printf '%s\n' "$wheel_md5" >"$A/wheel.so.md5"
log "R74-WHEEL-VERSION $version"
log "R74-WHEEL-MD5 $wheel_md5"
mkdir -p "$A/candidate-python"
cp -a "$V/lib/python3.14/site-packages/mlx" "$A/candidate-python/"
cp -a "$V"/lib/python3.14/site-packages/mlx-*.dist-info "$A/candidate-python/"
{
    printf '%s\n' "# R74 attempt $ATTEMPT manifest" '# Self-entries excluded.'
    for f in candidate-build.log session.log r74_build.sh wheel.version wheel.so.md5 venv.log; do
        if test -f "$A/$f"; then md5sum "$A/$f" | sed "s|$A/||"; fi
    done
} >"$A/MANIFEST.md"
log 'R74-CPU-BUILD-PREPARATION-DONE'
exit 0
