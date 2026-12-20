#!/bin/bash
# R94 rebuild entrypoint. Every invocation records its own build window and .so MD5.
set -u
W="${R94_CANDIDATE_REPO:-$HOME/r94-candidate}"
A="${R94_ATTEMPT_DIR:-$HOME/r94-attempt1}"
UV="${R94_UV:-$HOME/.local/bin/uv}"
BASE_PYTHON="${R94_BASE_PYTHON:-$HOME/r62-attempt1/venv/bin/python}"
V="${R94_BUILD_VENV:-$HOME/r94-venv}"
export TMPDIR=/var/tmp
mkdir -p "$A"
log() { printf '%s\n' "$*" | tee -a "$A/session.log"; }
if test -n "$(git -C "$W" status --porcelain)"; then
  log 'R94-BUILD-ABORT candidate worktree not clean'
  exit 4
fi
if test ! -x "$UV"; then UV=$(command -v uv); fi
if test ! -x "$V/bin/python"; then
  "$UV" venv --python "$BASE_PYTHON" "$V" >"$A/venv.log" 2>&1 || exit 6
fi
head=$(git -C "$W" rev-parse HEAD)
start_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
start_epoch=$(date +%s)
log "R94-BUILD-START iso=$start_iso epoch=$start_epoch head=$head"
(
  cd "$W" || exit 1
  CMAKE_ARGS='-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DMLX_BUILD_PYTHON_BINDINGS=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm' timeout 300s "$UV" pip install --python "$V/bin/python" --no-deps --reinstall --no-cache "$W"
) >"$A/candidate-build.log" 2>&1
build_rc=$?
so=$(find "$V" -path '*/site-packages/mlx/lib/libmlx.so' -print -quit 2>/dev/null)
wheel_md5=UNAVAILABLE
wheel_version=UNAVAILABLE
if test -n "$so" && test -f "$so"; then
  wheel_md5=$(md5sum "$so" | awk '{print $1}')
  wheel_version=$("$V/bin/python" -c 'import importlib.metadata; print(importlib.metadata.version("mlx"))' 2>/dev/null || printf 'UNAVAILABLE')
else
  build_rc=7
fi
done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
done_epoch=$(date +%s)
elapsed_s=$((done_epoch - start_epoch))
{
  printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\n' "$start_iso" "$start_epoch" "$done_iso" "$done_epoch"
  printf 'elapsed_s=%s\nso_md5=%s\nwheel_version=%s\nhead=%s\nbuild_rc=%s\nrc=%s\n' "$elapsed_s" "$wheel_md5" "$wheel_version" "$head" "$build_rc" "$build_rc"
} >"$A/build.env"
log "R94-BUILD-DONE iso=$done_iso epoch=$done_epoch elapsed_s=$elapsed_s so_md5=$wheel_md5 rc=$build_rc"
if test "$build_rc" -ne 0; then exit "$build_rc"; fi
printf '%s\n' "$wheel_version" >"$A/wheel.version"
printf '%s\n' "$wheel_md5" >"$A/wheel.so.md5"
printf '%s\n' "$head" >"$A/candidate.head"
exit 0
