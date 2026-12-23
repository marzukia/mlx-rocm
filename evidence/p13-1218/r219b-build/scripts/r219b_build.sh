#!/bin/bash
set -u
REPO=/var/tmp/r219b-lane
BUILD=<HOME>/tmp-r29/r219b-full-build
LOG=<HOME>/tmp-r29/r219b-full-build.log
SESSION=<HOME>/tmp-r29/r219b-full-build-session.env
PROOF=<HOME>/tmp-r29/r219b-config-proof.txt
MODE_FILE=<HOME>/tmp-r29/r219b-build-mode.txt
SCAN=<HOME>/tmp-r29/r219b-symbol-scan.txt
if [ -e "$BUILD" ] || [ -e "$REPO/build" ]; then
  echo 'R219B-ABORT clean build directory already present'
  exit 2
fi
exec 9>><HOME>/gpu.lock.1
if ! flock -n 9; then
  echo 'R219B-ABORT gpu lock held'
  exit 4
fi
printf 'r219b-clean-rocm-build-with-symbol-scan\n' >&9
ulimit -c 0
export HOME=<HOME> TMPDIR=<HOME>/tmp-r29 XDG_CACHE_HOME=<HOME>/tmp-r29/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CMAKE_BUILD_PARALLEL_LEVEL=$(nproc)
export CMAKE_ARGS='-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_PREFIX_PATH=/opt/rocm -Drocwmma_DIR=/opt/rocm/lib/cmake/rocwmma'
printf 'CONFIG_PROOF backend=ROCm amdgpu_architecture=gfx1201 prefix_path=/opt/rocm wmma_dependency_path=/opt/rocm/lib/cmake/rocwmma BUILD_MODE=CLEAN\n' | tee "$PROOF"
printf 'BUILD_MODE=CLEAN\n' > "$MODE_FILE"
stat -c 'source_path=%n source_mtime=%y source_inode=%i' "$REPO/mlx/backend/rocm/flash_attention_wmma.hip" >> "$MODE_FILE"
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
START_EPOCH=$(date +%s)
cd "$REPO" || exit 5
HEAD=$(git rev-parse HEAD)
if [ "$HEAD" != cccb76a736ed522f657fe715d145e9b3f4f015c7 ]; then
  echo "R219B-ABORT source_head=$HEAD"
  exit 5
fi
<HOME>/.venvs/mlx-rocm-p13/bin/python setup.py build_ext --inplace --build-temp "$BUILD" > "$LOG" 2>&1
BUILD_RC=$?
DONE_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
DONE_EPOCH=$(date +%s)
ELAPSED=$((DONE_EPOCH - START_EPOCH))
OBJECT_GATE=PASS
OBJECT=$(find "$BUILD" "$REPO/build" -type f -name '*flash_attention_wmma*.o' 2>/dev/null | head -1)
if [ -n "$OBJECT" ]; then
  stat -c 'object_path=%n object_mtime=%y object_inode=%i' "$OBJECT" >> "$MODE_FILE"
else
  OBJECT_GATE=FAIL
  echo 'object_missing=true' >> "$MODE_FILE"
fi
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
WHEEL_MD5=missing
DURABLE_MD5=missing
DURABLE=<HOME>/mlx-rocm/evidence/r219b-1218/libmlx.so
if [ -f "$REPO/python/mlx/lib/libmlx.so" ]; then
  WHEEL_MD5=$(md5sum "$REPO/python/mlx/lib/libmlx.so" | cut -d' ' -f1)
  mkdir -p "$(dirname "$DURABLE")"
  cp "$REPO/python/mlx/lib/libmlx.so" "$DURABLE"
  DURABLE_MD5=$(md5sum "$DURABLE" | cut -d' ' -f1)
fi
SYMBOL_GATE=PASS
: > "$SCAN"
if [ -f "$REPO/python/mlx/lib/libmlx.so" ]; then
  nm -D "$REPO/python/mlx/lib/libmlx.so" 2>/dev/null | c++filt | grep -F 'sdpa_flash_wmma_smem' >> "$SCAN" || true
fi
while IFS= read -r SO; do
  COUNT=$(nm -D --undefined-only "$SO" 2>/dev/null | c++filt | grep -F 'sdpa_flash_wmma_smem' | wc -l)
  echo "UNRESOLVED_SYMBOL_SCAN file=$SO count=$COUNT" >> "$SCAN"
  if [ "$COUNT" -ne 0 ]; then
    SYMBOL_GATE=FAIL
  fi
done < <(find "$REPO/python" -type f -name '*.so' | sort)
IMPORT_GATE=FAIL
if [ "$SYMBOL_GATE" = PASS ]; then
  PYTHONPATH="$REPO/python:<HOME>/.venvs/mlx-rocm-p13/lib/python3.14/site-packages" <HOME>/.venvs/mlx-rocm-p13/bin/python -c 'import mlx.core as mx; print("IMPORT_GATE=PASS")' >> "$SCAN" 2>&1
  if [ "$?" -eq 0 ]; then
    IMPORT_GATE=PASS
  fi
fi
SCAN_DONE_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
printf 'start_iso=%s\ndone_iso=%s\nelapsed_s=%s\nbuild_rc=%s\nconfig_gate=%s\nsource_head=%s\nbuild_temp=%s\nbuild_mode=CLEAN\nobject_gate=%s\nsymbol_gate=%s\nimport_gate=%s\nwheel_md5=%s\ndurable_md5=%s\ndurable_path=%s\ncmake_args=%s\nmode_file=%s\nsymbol_scan=%s\nscan_done_iso=%s\n' "$START_ISO" "$DONE_ISO" "$ELAPSED" "$BUILD_RC" "$CONFIG_GATE" "$HEAD" "$BUILD" "$OBJECT_GATE" "$SYMBOL_GATE" "$IMPORT_GATE" "$WHEEL_MD5" "$DURABLE_MD5" "$DURABLE" "$CMAKE_ARGS" "$MODE_FILE" "$SCAN" "$SCAN_DONE_ISO" > "$SESSION"
if [ "$BUILD_RC" -ne 0 ]; then
  exit "$BUILD_RC"
fi
if [ "$CONFIG_GATE" != PASS ]; then
  exit 90
fi
if [ "$OBJECT_GATE" != PASS ]; then
  exit 91
fi
if [ "$SYMBOL_GATE" != PASS ]; then
  exit 92
fi
if [ "$IMPORT_GATE" != PASS ]; then
  exit 93
fi
cat "$MODE_FILE"
cat "$SCAN"
printf 'start_iso=%s done_iso=%s elapsed_s=%s build_rc=%s config_gate=%s object_gate=%s symbol_gate=%s import_gate=%s source_head=%s wheel_md5=%s durable_md5=%s\n' "$START_ISO" "$DONE_ISO" "$ELAPSED" "$BUILD_RC" "$CONFIG_GATE" "$OBJECT_GATE" "$SYMBOL_GATE" "$IMPORT_GATE" "$HEAD" "$WHEEL_MD5" "$DURABLE_MD5"
