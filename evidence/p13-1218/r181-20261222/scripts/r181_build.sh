#!/bin/bash
set -u
export HOME=/var/tmp XDG_CACHE_HOME=/var/tmp TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1
ROOT=/var/tmp/r181-lane
TARGET=/var/tmp/r181-target
OUT=/var/tmp/r181-build
HEAD=4149b57fe13e6d1d4c5fc95b1d0b39acdf3b0277
if [ -e "$ROOT" ] || [ -e "$TARGET" ] || [ -e "$OUT" ]; then
  echo "R181-BUILD-ABORT scratch_exists" >&2
  exit 2
fi
mkdir -p "$OUT"
exec 9>><HOME>/gpu.lock.1
if ! flock -n 9; then
  echo "R181-BUILD-ABORT gpu_lock_held" >&2
  exit 4
fi
START=$(date +%s)
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
log() { printf '%s\n' "$*" | tee -a "$OUT/driver.log"; }
log "R181-BUILD-START iso=$START_ISO head=$HEAD"
git clone --no-hardlinks --branch candidate/r116-retile <HOME>/mlx-rocm "$ROOT" >"$OUT/clone.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then
  log "R181-BUILD-CLONE-FAIL rc=$rc"
  exit "$rc"
fi
actual=$(git -C "$ROOT" rev-parse HEAD)
if [ "$actual" != "$HEAD" ]; then
  log "R181-BUILD-HEAD-MISMATCH actual=$actual"
  exit 2
fi
CMAKE_ARGS='-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DMLX_BUILD_PYTHON_BINDINGS=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm' \
CMAKE_BUILD_PARALLEL_LEVEL=8 \
  timeout 240 <HOME>/.local/bin/uv pip install --python <HOME>/.venvs/mlx-rocm-p13/bin/python --no-deps --reinstall --target "$TARGET" "$ROOT" >"$OUT/build.log" 2>&1
rc=$?
DONE=$(date +%s)
DONE_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
ELAPSED=$((DONE-START))
if [ "$rc" -eq 0 ] && [ -f "$TARGET/mlx/lib/libmlx.so" ]; then
  MD5=$(md5sum "$TARGET/mlx/lib/libmlx.so" | cut -d' ' -f1)
else
  MD5=NOT_AVAILABLE
fi
{
  printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\nelapsed_s=%s\n' "$START_ISO" "$START" "$DONE_ISO" "$DONE" "$ELAPSED"
  printf 'head=%s\nlibrary_md5=%s\nbuild_rc=%s\nrc=%s\n' "$actual" "$MD5" "$rc" "$rc"
} >"$OUT/build.env"
log "R181-BUILD-DONE iso=$DONE_ISO elapsed_s=$ELAPSED head=$actual library_md5=$MD5 rc=$rc"
exit "$rc"
