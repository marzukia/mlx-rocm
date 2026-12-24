#!/bin/bash
set -u
REPO=/var/tmp/r426-lane
BUILD=/var/tmp/r426-build
DEP=/var/tmp/r426-python
LOG=/var/tmp/r426-build.log
SESSION=/var/tmp/r426-build-session.env
SCAN=/var/tmp/r426-symbol-scan.txt
EXPECTED_HEAD=fc11ae4bfe0fade56bf84dca5f863659d9944df7
EXPECTED_GENERATE=4ad7ae0aa223e98f799cccc0f0149a0f
EXPECTED_CACHE=b42ec192015b9ec61f8645eed49922f7
if [ -e "$BUILD" ] || [ -e "$REPO/build" ] || [ -e "$DEP" ]; then
  echo 'R426-ABORT build or dependency directory already present'
  exit 2
fi
exec 9>>/var/tmp/gpu.lock.1
if ! flock -n 9; then
  echo 'R426-ABORT gpu lock held'
  exit 4
fi
printf '%s\n' 'r426-stripped-build' >&9
ulimit -c 0
export HOME=/home/andryo TMPDIR=/var/tmp XDG_CACHE_HOME=/var/tmp/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CMAKE_BUILD_PARALLEL_LEVEL=$(nproc)
export CMAKE_ARGS='-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_PREFIX_PATH=/opt/rocm -Drocwmma_DIR=/opt/rocm/lib/cmake/rocwmma'
cd "$REPO" || exit 5
HEAD=$(git rev-parse HEAD)
if [ "$HEAD" != "$EXPECTED_HEAD" ]; then
  echo "R426-ABORT source_head=$HEAD expected=$EXPECTED_HEAD"
  exit 5
fi
if [ -n "$(git status --porcelain)" ]; then
  echo 'R426-ABORT source worktree not clean'
  exit 5
fi
mkdir -p "$DEP"
cp -a /var/tmp/r309-python/mlx_lm "$DEP/"
GENERATE_MD5=$(md5sum "$DEP/mlx_lm/generate.py" | cut -d' ' -f1)
CACHE_MD5=$(md5sum "$DEP/mlx_lm/models/cache.py" | cut -d' ' -f1)
DEP_GATE=PASS
if [ "$GENERATE_MD5" != "$EXPECTED_GENERATE" ] || [ "$CACHE_MD5" != "$EXPECTED_CACHE" ]; then DEP_GATE=FAIL; fi
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
START_EPOCH=$(date +%s)
timeout 240s /home/andryo/.venvs/mlx-rocm-p13/bin/python setup.py build_ext --inplace --build-temp "$BUILD" >"$LOG" 2>&1
BUILD_RC=$?
DONE_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
DONE_EPOCH=$(date +%s)
ELAPSED=$((DONE_EPOCH - START_EPOCH))
CONFIG_GATE=PASS
for pattern in 'ROCm backend' 'gfx1201'; do
  if ! grep -q "$pattern" "$LOG"; then CONFIG_GATE=FAIL; fi
done
if ! grep -q 'MLX_BUILD_ROCM:BOOL=ON' "$BUILD/mlx.core/CMakeCache.txt" 2>/dev/null; then CONFIG_GATE=FAIL; fi
if ! grep -q 'rocwmma_DIR:UNINITIALIZED=/opt/rocm/lib/cmake/rocwmma' "$BUILD/mlx.core/CMakeCache.txt" 2>/dev/null; then CONFIG_GATE=FAIL; fi
WHEEL_MD5=missing
CORE_MD5=missing
LIB=$(find "$REPO/python" -type f -path '*/mlx/lib/libmlx.so' -print -quit 2>/dev/null)
CORE=$(find "$REPO/python" -type f -name 'core*.so' -print -quit 2>/dev/null)
if [ -n "$LIB" ] && [ -f "$LIB" ]; then WHEEL_MD5=$(md5sum "$LIB" | cut -d' ' -f1); fi
if [ -n "$CORE" ] && [ -f "$CORE" ]; then CORE_MD5=$(md5sum "$CORE" | cut -d' ' -f1); fi
SYMBOL_GATE=PASS
: >"$SCAN"
for SO in "$LIB" "$CORE"; do
  if [ -n "$SO" ] && [ -f "$SO" ]; then
    echo "UNRESOLVED_SYMBOL_SCAN file=$SO" >>"$SCAN"
    nm -D --undefined-only "$SO" 2>/dev/null | c++filt | grep -E 'broadcast|concatenate_gpu|SliceUpdate' >>"$SCAN" || true
  fi
done
if grep -Eq 'concatenate_gpu|SliceUpdate' "$SCAN"; then SYMBOL_GATE=FAIL; fi
IMPORT_GATE=FAIL
if [ "$BUILD_RC" -eq 0 ] && [ -n "$LIB" ] && [ -n "$CORE" ] && [ "$DEP_GATE" = PASS ]; then
  if PYTHONPATH="$REPO/python:$DEP:/home/andryo/.venvs/mlx-rocm-p13/lib/python3.14/site-packages" /home/andryo/.venvs/mlx-rocm-p13/bin/python -c 'import mlx.core as mx; import mlx_lm.generate; print("IMPORT_GATE=PASS")' >>"$SCAN" 2>&1; then IMPORT_GATE=PASS; fi
fi
printf 'start_iso=%s\ndone_iso=%s\nelapsed_s=%s\nbuild_rc=%s\nconfig_gate=%s\nsymbol_gate=%s\ndependency_gate=%s\nimport_gate=%s\nsource_head=%s\nwheel_md5=%s\ncore_md5=%s\ngenerate_md5=%s\ncache_md5=%s\ndependency_root=%s\ndependency_source=/var/tmp/r309-python\nbuild_temp=%s\nbuild_cap_s=240\n' "$START_ISO" "$DONE_ISO" "$ELAPSED" "$BUILD_RC" "$CONFIG_GATE" "$SYMBOL_GATE" "$DEP_GATE" "$IMPORT_GATE" "$HEAD" "$WHEEL_MD5" "$CORE_MD5" "$GENERATE_MD5" "$CACHE_MD5" "$DEP" "$BUILD" >"$SESSION"
printf 'R426-BUILD-DONE start=%s done=%s elapsed_s=%s build_rc=%s config_gate=%s symbol_gate=%s dependency_gate=%s import_gate=%s wheel_md5=%s core_md5=%s generate_md5=%s\n' "$START_ISO" "$DONE_ISO" "$ELAPSED" "$BUILD_RC" "$CONFIG_GATE" "$SYMBOL_GATE" "$DEP_GATE" "$IMPORT_GATE" "$WHEEL_MD5" "$CORE_MD5" "$GENERATE_MD5"
cat "$SCAN"
if [ "$BUILD_RC" -ne 0 ]; then exit "$BUILD_RC"; fi
if [ "$CONFIG_GATE" != PASS ] || [ "$SYMBOL_GATE" != PASS ] || [ "$DEP_GATE" != PASS ] || [ "$IMPORT_GATE" != PASS ]; then exit 90; fi
exit 0
