#!/bin/bash
set -u
REPO=/var/tmp/r217-lane
BUILD=<HOME>/tmp-r29/r217-full-build
LOG=<HOME>/tmp-r29/r217-full-build.log
SESSION=<HOME>/tmp-r29/r217-full-build-session.env
PROOF=<HOME>/tmp-r29/r217-config-proof.txt
if [ -e "$BUILD" ]; then
  echo 'R216B-ABORT build directory already present'
  exit 2
fi
exec 9>><HOME>/gpu.lock.1
if ! flock -n 9; then
  echo 'R216B-ABORT gpu lock held'
  exit 4
fi
printf 'r217-launch-wide-rocm-build\n' >&9
ulimit -c 0
export HOME=<HOME> TMPDIR=<HOME>/tmp-r29 XDG_CACHE_HOME=<HOME>/tmp-r29/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CMAKE_BUILD_PARALLEL_LEVEL=$(nproc)
export CMAKE_ARGS='-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_PREFIX_PATH=/opt/rocm -Drocwmma_DIR=/opt/rocm/lib/cmake/rocwmma'
printf 'CONFIG_PROOF backend=ROCm amdgpu_architecture=gfx1201 prefix_path=/opt/rocm wmma_dependency_path=/opt/rocm/lib/cmake/rocwmma\n' | tee "$PROOF"
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
START_EPOCH=$(date +%s)
cd "$REPO" || exit 5
HEAD=$(git rev-parse HEAD)
if [ "$HEAD" != a470bfae9d747b15f415fa924d25a000145c0111 ]; then
  echo "R216B-ABORT source_head=$HEAD"
  exit 5
fi
<HOME>/.venvs/mlx-rocm-p13/bin/python setup.py build_ext --inplace --build-temp "$BUILD" > "$LOG" 2>&1
BUILD_RC=$?
CONFIG_GATE=PASS
for pattern in 'ROCm backend' 'gfx1201' 'ROCm WMMA support: ON'; do
  if ! grep -q "$pattern" "$LOG"; then
    CONFIG_GATE=FAIL
  fi
done
if ! grep -q 'MLX_BUILD_ROCM:BOOL=ON' "$BUILD/mlx.core/CMakeCache.txt"; then
  CONFIG_GATE=FAIL
fi
if ! grep -q 'rocwmma_DIR:UNINITIALIZED=/opt/rocm/lib/cmake/rocwmma' "$BUILD/mlx.core/CMakeCache.txt"; then
  CONFIG_GATE=FAIL
fi
DONE_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
DONE_EPOCH=$(date +%s)
ELAPSED=$((DONE_EPOCH - START_EPOCH))
WHEEL_MD5=missing
DURABLE_MD5=missing
DURABLE=<HOME>/mlx-rocm/evidence/r217-1218/libmlx.so
if [ -f "$REPO/python/mlx/lib/libmlx.so" ]; then
  WHEEL_MD5=$(md5sum "$REPO/python/mlx/lib/libmlx.so" | cut -d' ' -f1)
  mkdir -p "$(dirname "$DURABLE")"
  cp "$REPO/python/mlx/lib/libmlx.so" "$DURABLE"
  DURABLE_MD5=$(md5sum "$DURABLE" | cut -d' ' -f1)
fi
printf 'start_iso=%s\ndone_iso=%s\nelapsed_s=%s\nbuild_rc=%s\nconfig_gate=%s\nsource_head=%s\nbuild_temp=%s\nwheel_md5=%s\ndurable_md5=%s\ndurable_path=%s\ncmake_args=%s\n' "$START_ISO" "$DONE_ISO" "$ELAPSED" "$BUILD_RC" "$CONFIG_GATE" "$HEAD" "$BUILD" "$WHEEL_MD5" "$DURABLE_MD5" "$DURABLE" "$CMAKE_ARGS" > "$SESSION"
if [ "$BUILD_RC" -ne 0 ]; then
  exit "$BUILD_RC"
fi
if [ "$CONFIG_GATE" != PASS ]; then
  exit 90
fi
printf 'start_iso=%s done_iso=%s elapsed_s=%s build_rc=%s config_gate=%s source_head=%s wheel_md5=%s durable_md5=%s\n' "$START_ISO" "$DONE_ISO" "$ELAPSED" "$BUILD_RC" "$CONFIG_GATE" "$HEAD" "$WHEEL_MD5" "$DURABLE_MD5"
