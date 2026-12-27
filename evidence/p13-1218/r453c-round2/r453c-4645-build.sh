#!/bin/bash
# R453c round-2 candidate build (C25: one tree per build).
# tree = candidate/r453c-round2-wide (merge of main 5708a002 + lane 391666ca + the float32 wide admission).
set -u
A=/var/tmp/r453c-4645
UV=/home/andryo/.local/bin/uv
V=$A/venv
W=$A/tree
mkdir -p "$A"
log() { printf '%s\n' "$*" | tee -a "$A/build.log"; }
log "R453C-BUILD-START $(date -u +%Y-%m-%dT%H:%M:%SZ)"
git -C /home/andryo/mlx-rocm fetch origin candidate/r453c-round2-wide 2>&1 | tail -1
git -C /home/andryo/mlx-rocm worktree remove --force "$W" 2>/dev/null
git -C /home/andryo/mlx-rocm worktree add --detach "$W" candidate/r453c-round2-wide 2>&1 | tail -1
HEAD=$(git -C "$W" rev-parse HEAD)
log "R453C-TREE-HEAD $HEAD"
log "R453C-DIFF-FILES (tree vs main 5708a002):"
git -C "$W" diff --name-only 5708a002..HEAD | tee -a "$A/build.log" | tail -30
if test ! -x "$V/bin/python"; then
  "$UV" venv --python 3.14 "$V" >"$A/venv.log" 2>&1 || { log "R453C-ABORT venv rc=$?"; exit 6; }
fi
log "R453C-VENV $( "$V/bin/python" --version 2>&1 )"
(
  cd "$W" || exit 1
  export TMPDIR=/var/tmp
  CMAKE_ARGS='-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DMLX_BUILD_PYTHON_BINDINGS=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm' \
  CMAKE_BUILD_PARALLEL_LEVEL=8 \
  timeout 5400 "$UV" pip install --python "$V/bin/python" --no-deps --reinstall --no-cache "$W"
) >"$A/candidate-build.log" 2>&1
rc=$?
log "R453C-BUILD-DONE rc=$rc"
if test "$rc" -ne 0; then exit "$rc"; fi
so="$V/lib/python3.14/site-packages/mlx/lib/libmlx.so"
version=$("$V/bin/python" -c 'import importlib.metadata; print(importlib.metadata.version("mlx"))')
wheel_md5=$(md5sum "$so" | awk '{print $1}')
printf '%s\n' "$version" >"$A/wheel.version"
printf '%s\n' "$wheel_md5" >"$A/wheel.so.md5"
log "R453C-WHEEL-VERSION $version"
log "R453C-WHEEL-MD5 $wheel_md5"
log "R453C-PREFLIGHT resolved template instantiations (nm):"
nm -C "$so" 2>/dev/null | grep -a "qmv_wide_kernel" | tee -a "$A/build.log"
log "R453C-BUILD-OK"
exit 0
