#!/bin/bash
set -u
W="$HOME/r79-register-attention"
A="${R79_ATTEMPT_DIR:-$HOME/r79-attempt1}"
UV="$HOME/.local/bin/uv"
BASE_PYTHON="$HOME/r62-attempt1/venv/bin/python"
V="$A/venv"
EXPECTED_HEAD=ad68af9ff436161a419f2438e5823c3e5a9dc344
export TMPDIR=/var/tmp
mkdir -p "$A"
log() { printf '%s\n' "$*" | tee -a "$A/session.log"; }
if test -n "$(git -C "$W" status --porcelain)"; then
  log 'R79-BUILD-ABORT candidate worktree not clean'
  exit 4
fi
actual_head=$(git -C "$W" rev-parse HEAD)
if test "$actual_head" != "$EXPECTED_HEAD"; then
  log "R79-BUILD-ABORT head mismatch actual=$actual_head"
  exit 5
fi
if test ! -x "$UV"; then UV=$(command -v uv); fi
if test ! -x "$V/bin/python"; then
  "$UV" venv --python "$BASE_PYTHON" "$V" >"$A/venv.log" 2>&1 || exit 6
fi
date +%s >"$A/session.start.epoch"
log "R79-BUILD-START $(date -u +%Y-%m-%dT%H:%M:%SZ) head=$EXPECTED_HEAD"
(
  cd "$W" || exit 1
  CMAKE_ARGS='-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DMLX_BUILD_PYTHON_BINDINGS=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm' timeout 300s "$UV" pip install --python "$V/bin/python" --no-deps --reinstall --no-cache "$W"
) >"$A/candidate-build.log" 2>&1
rc=$?
log "R79-BUILD-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$rc"
if test "$rc" -ne 0; then exit "$rc"; fi
so=$(find "$V/lib" -path '*/site-packages/mlx/lib/libmlx.so' -print -quit)
if test -z "$so" || test ! -f "$so"; then
  log 'R79-BUILD-ABORT libmlx.so missing'
  exit 7
fi
version=$("$V/bin/python" -c 'import importlib.metadata; print(importlib.metadata.version("mlx"))')
wheel_md5=$(md5sum "$so" | awk '{print $1}')
printf '%s\n' "$version" >"$A/wheel.version"
printf '%s\n' "$wheel_md5" >"$A/wheel.so.md5"
printf '%s\n' "$EXPECTED_HEAD" >"$A/candidate.head"
mkdir -p "$A/candidate-python"
cp -a "$(dirname "$(dirname "$so")")" "$A/candidate-python/"
cp -a "$V"/lib/python3.14/site-packages/mlx-*.dist-info "$A/candidate-python/"
log "R79-WHEEL-VERSION $version"
log "R79-WHEEL-MD5 $wheel_md5"
log 'R79-BUILD-PREPARATION-DONE'
exit 0
