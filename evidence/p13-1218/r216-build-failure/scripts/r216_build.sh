#!/bin/bash
set -u
REPO=/var/tmp/r216-lane
BUILD=<HOME>/tmp-r29/r216-full-build
LOG=<HOME>/tmp-r29/r216-full-build.log
SESSION=<HOME>/tmp-r29/r216-full-build-session.env
if [ -e "$BUILD" ]; then
  echo 'R216-ABORT build directory already present'
  exit 2
fi
exec 9>><HOME>/gpu.lock.1
if ! flock -n 9; then
  echo 'R216-ABORT gpu lock held'
  exit 4
fi
printf 'r216-single-full-build\n' >&9
ulimit -c 0
export HOME=<HOME> TMPDIR=<HOME>/tmp-r29 XDG_CACHE_HOME=<HOME>/tmp-r29/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CMAKE_BUILD_PARALLEL_LEVEL=$(nproc)
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
START_EPOCH=$(date +%s)
cd "$REPO" || exit 5
HEAD=$(git rev-parse HEAD)
if [ "$HEAD" != 1037c6c69aa538fbcaba01d0a0957637db5e1456 ]; then
  echo "R216-ABORT source_head=$HEAD"
  exit 5
fi
<HOME>/.venvs/mlx-rocm-p13/bin/python setup.py build_ext --inplace --build-temp "$BUILD" > "$LOG" 2>&1
RC=$?
DONE_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
DONE_EPOCH=$(date +%s)
ELAPSED=$((DONE_EPOCH - START_EPOCH))
WHEEL_MD5=missing
DURABLE_MD5=missing
DURABLE=<HOME>/mlx-rocm/evidence/r216-1218/libmlx.so
if [ -f "$REPO/python/mlx/lib/libmlx.so" ]; then
  WHEEL_MD5=$(md5sum "$REPO/python/mlx/lib/libmlx.so" | cut -d' ' -f1)
  mkdir -p "$(dirname "$DURABLE")"
  cp "$REPO/python/mlx/lib/libmlx.so" "$DURABLE"
  DURABLE_MD5=$(md5sum "$DURABLE" | cut -d' ' -f1)
fi
printf 'start_iso=%s\ndone_iso=%s\nelapsed_s=%s\nrc=%s\nsource_head=%s\nbuild_temp=%s\nwheel_md5=%s\ndurable_md5=%s\ndurable_path=%s\n' "$START_ISO" "$DONE_ISO" "$ELAPSED" "$RC" "$HEAD" "$BUILD" "$WHEEL_MD5" "$DURABLE_MD5" "$DURABLE" > "$SESSION"
printf 'start_iso=%s done_iso=%s elapsed_s=%s rc=%s source_head=%s wheel_md5=%s durable_md5=%s\n' "$START_ISO" "$DONE_ISO" "$ELAPSED" "$RC" "$HEAD" "$WHEEL_MD5" "$DURABLE_MD5"
exit "$RC"
