#!/bin/bash
set -u
W="${R110_CANDIDATE_REPO:-/home/andryo/r110-fused-unpack}"
A="${R110_ATTEMPT_DIR:-/home/andryo/r110-attempt1}"
UV="${R110_UV:-/home/andryo/.local/bin/uv}"
BASE_PYTHON="${R110_BASE_PYTHON:-/home/andryo/r62-attempt1/venv/bin/python}"
V="${R110_BUILD_VENV:-/home/andryo/r110-venv}"
EXPECTED_HEAD="${R110_EXPECTED_HEAD:-}"
export TMPDIR=/var/tmp
mkdir -p "$A"
log() { printf '%s\n' "$*" | tee -a "$A/session.log"; }
fail() { log "R110-BUILD-ABORT $*"; exit 1; }
[ -n "$EXPECTED_HEAD" ] || fail 'R110_EXPECTED_HEAD is required'
actual_head=$(git -C "$W" rev-parse HEAD) || fail 'candidate head unavailable'
[ "$actual_head" = "$EXPECTED_HEAD" ] || fail "head_mismatch actual=$actual_head expected=$EXPECTED_HEAD"
[ -z "$(git -C "$W" status --porcelain)" ] || fail 'candidate worktree not clean'
[ -x "$UV" ] || fail 'uv missing'
if [ ! -x "$V/bin/python" ]; then
  "$UV" venv --python "$BASE_PYTHON" "$V" >"$A/venv.log" 2>&1 || fail 'venv creation failed'
fi
start_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
start_epoch=$(date +%s)
log "R110-BUILD-START iso=$start_iso epoch=$start_epoch head=$actual_head"
(
  cd "$W" || exit 1
  CMAKE_ARGS='-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DMLX_BUILD_PYTHON_BINDINGS=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm' timeout "${R110_BUILD_TIMEOUT:-120}s" "$UV" pip install --python "$V/bin/python" --no-deps --reinstall --no-cache "$W"
) >"$A/candidate-build.log" 2>&1
build_rc=$?
so=$(find "$V" -path '*/site-packages/mlx/lib/libmlx.so' -print -quit 2>/dev/null)
wheel_md5=UNAVAILABLE
wheel_version=UNAVAILABLE
if [ -n "$so" ] && [ -f "$so" ]; then
  wheel_md5=$(md5sum "$so" | cut -d' ' -f1)
  wheel_version=$("$V/bin/python" -c 'import importlib.metadata; print(importlib.metadata.version("mlx"))' 2>/dev/null || printf 'UNAVAILABLE')
else
  build_rc=8
fi
done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
done_epoch=$(date +%s)
elapsed_s=$((done_epoch - start_epoch))
{
  printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\n' "$start_iso" "$start_epoch" "$done_iso" "$done_epoch"
  printf 'elapsed_s=%s\nso_md5=%s\nlibrary_md5=%s\nwheel_version=%s\nhead=%s\nbuild_rc=%s\nrc=%s\n' "$elapsed_s" "$wheel_md5" "$wheel_md5" "$wheel_version" "$actual_head" "$build_rc" "$build_rc"
} >"$A/build.env"
log "R110-BUILD-DONE iso=$done_iso epoch=$done_epoch elapsed_s=$elapsed_s library_md5=$wheel_md5 rc=$build_rc"
if [ "$build_rc" -ne 0 ]; then exit "$build_rc"; fi
printf '%s\n' "$wheel_version" >"$A/wheel.version"
printf '%s\n' "$wheel_md5" >"$A/wheel.so.md5"
printf '%s\n' "$actual_head" >"$A/candidate.head"
exit 0
