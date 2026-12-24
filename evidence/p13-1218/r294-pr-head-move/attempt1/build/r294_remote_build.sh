#!/bin/bash
set -u
REPO=/var/tmp/r294-lane
BUILD=/var/tmp/r294-build
DEP=/var/tmp/r294-python
LOG=/var/tmp/r294-build.log
SESSION=/var/tmp/r294-build-session.env
SCAN=/var/tmp/r294-symbol-scan.txt
EXPECTED_HEAD=ec9afe467ae670fef79f32ec77b04b861336b49a
if [ -e "$BUILD" ] || [ -e "$REPO/build" ] || [ -e "$DEP" ]; then
  echo 'R294-ABORT build or dependency directory already present'
  exit 2
fi
exec 9>>/var/tmp/gpu.lock.1
if ! flock -n 9; then
  echo 'R294-ABORT gpu lock held'
  exit 4
fi
printf '%s\n' 'r294-pr-head-build' >&9
ulimit -c 0
export HOME=<OPERATOR_HOME> TMPDIR=/var/tmp XDG_CACHE_HOME=/var/tmp/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CMAKE_BUILD_PARALLEL_LEVEL=$(nproc)
export CMAKE_ARGS='-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_PREFIX_PATH=/opt/rocm -Drocwmma_DIR=/opt/rocm/lib/cmake/rocwmma'
cd "$REPO" || exit 5
HEAD=$(git rev-parse HEAD)
if [ "$HEAD" != "$EXPECTED_HEAD" ]; then
  echo "R294-ABORT source_head=$HEAD expected=$EXPECTED_HEAD"
  exit 5
fi
if [ -n "$(git status --porcelain)" ]; then
  echo 'R294-ABORT source worktree not clean'
  exit 5
fi
printf '%s\n' 'R294_BASE_CLAUSE'
git diff --stat ff7bb2589018cc079e375d65d5d44e89dc19fffc..HEAD -- mlx/ python/ scripts/
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
START_EPOCH=$(date +%s)
timeout 240s <OPERATOR_HOME>/.venvs/mlx-rocm-p13/bin/python setup.py build_ext --inplace --build-temp "$BUILD" >"$LOG" 2>&1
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
IMPORT_GATE=FAIL
GENERATE_MD5=missing
CACHE_MD5=missing
if [ "$BUILD_RC" -eq 0 ] && [ -n "$LIB" ] && [ -n "$CORE" ]; then
  mkdir -p "$DEP"
  cp -a <OPERATOR_HOME>/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx_lm "$DEP/"
  <OPERATOR_HOME>/.venvs/mlx-rocm-p13/bin/python "$REPO/scripts/p7_overlay.py" <OPERATOR_HOME>/.venvs/mlx-rocm-p13/bin/python "$DEP/mlx_lm/generate.py" >>"$SCAN" 2>&1
  OVERLAY_RC=$?
  if [ "$OVERLAY_RC" -eq 0 ]; then
    GENERATE_MD5=$(md5sum "$DEP/mlx_lm/generate.py" | cut -d' ' -f1)
    CACHE_MD5=$(md5sum "$DEP/mlx_lm/models/cache.py" | cut -d' ' -f1)
    PYTHONPATH="$REPO/python:$DEP:<OPERATOR_HOME>/.venvs/mlx-rocm-p13/lib/python3.14/site-packages" <OPERATOR_HOME>/.venvs/mlx-rocm-p13/bin/python -c 'import mlx.core as mx; import mlx_lm.generate; print("IMPORT_GATE=PASS")' >>"$SCAN" 2>&1
    if [ "$?" -eq 0 ]; then IMPORT_GATE=PASS; fi
  fi
fi
printf 'start_iso=%s\ndone_iso=%s\nelapsed_s=%s\nbuild_rc=%s\nconfig_gate=%s\nsymbol_gate=%s\nimport_gate=%s\nsource_head=%s\nwheel_md5=%s\ncore_md5=%s\ngenerate_md5=%s\ncache_md5=%s\ndependency_root=%s\nbuild_temp=%s\nbuild_cap_s=240\n' "$START_ISO" "$DONE_ISO" "$ELAPSED" "$BUILD_RC" "$CONFIG_GATE" "$SYMBOL_GATE" "$IMPORT_GATE" "$HEAD" "$WHEEL_MD5" "$CORE_MD5" "$GENERATE_MD5" "$CACHE_MD5" "$DEP" "$BUILD" >"$SESSION"
printf 'R294-BUILD-DONE start=%s done=%s elapsed_s=%s build_rc=%s config_gate=%s symbol_gate=%s import_gate=%s wheel_md5=%s core_md5=%s generate_md5=%s\n' "$START_ISO" "$DONE_ISO" "$ELAPSED" "$BUILD_RC" "$CONFIG_GATE" "$SYMBOL_GATE" "$IMPORT_GATE" "$WHEEL_MD5" "$CORE_MD5" "$GENERATE_MD5"
cat "$SCAN"
if [ "$BUILD_RC" -ne 0 ]; then exit "$BUILD_RC"; fi
if [ "$CONFIG_GATE" != PASS ] || [ "$SYMBOL_GATE" != PASS ] || [ "$IMPORT_GATE" != PASS ]; then exit 90; fi
exit 0
