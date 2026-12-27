#!/bin/bash
set -u
REPO=/var/tmp/r255-scratch-lane
BUILD=/var/tmp/r255-scratch-build
LOG=/var/tmp/r255-scratch-build.log
SESSION=/var/tmp/r255-scratch-session.env
SCAN=/var/tmp/r255-scratch-symbol-scan.txt
EXPECTED_HEAD=8bac277c222991fa1e2e129857ba4425910c5013
if [ -e "$BUILD" ] || [ -e "$REPO/build" ]; then
  echo 'R255-ABORT build directory already present'
  exit 2
fi
exec 9>>/var/tmp/gpu.lock.1
if ! flock -n 9; then
  echo 'R255-ABORT gpu lock held'
  exit 4
fi
printf '%s\n' 'r255-scratch-knob-build' >&9
ulimit -c 0
export HOME=<HOME> TMPDIR=/var/tmp XDG_CACHE_HOME=/var/tmp/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CMAKE_BUILD_PARALLEL_LEVEL=$(nproc)
export CMAKE_ARGS='-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_PREFIX_PATH=/opt/rocm -Drocwmma_DIR=/opt/rocm/lib/cmake/rocwmma'
cd "$REPO" || exit 5
HEAD=$(git rev-parse HEAD)
if [ "$HEAD" != "$EXPECTED_HEAD" ]; then
  echo "R255-ABORT source_head=$HEAD expected=$EXPECTED_HEAD"
  exit 5
fi
if [ -n "$(git status --porcelain)" ]; then
  echo "R255-ABORT source worktree not clean"
  exit 5
fi
printf '%s\n' 'R255_BASE_CLAUSE'
git diff --stat ff7bb2589018cc079e375d65d5d44e89dc19fffc..HEAD -- mlx/ python/
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
START_EPOCH=$(date +%s)
timeout 300s <HOME>/.venvs/mlx-rocm-p13/bin/python setup.py build_ext --inplace --build-temp "$BUILD" >"$LOG" 2>&1
BUILD_RC=$?
DONE_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
DONE_EPOCH=$(date +%s)
ELAPSED=$((DONE_EPOCH - START_EPOCH))
CONFIG_GATE=PASS
for pattern in 'ROCm backend' 'gfx1201'; do
  if ! grep -q "$pattern" "$LOG"; then
    CONFIG_GATE=FAIL
  fi
done
if ! grep -q 'MLX_BUILD_ROCM:BOOL=ON' "$BUILD/mlx.core/CMakeCache.txt" 2>/dev/null; then
  CONFIG_GATE=FAIL
fi
if ! grep -q 'rocwmma_DIR:UNINITIALIZED=/opt/rocm/lib/cmake/rocwmma' "$BUILD/mlx.core/CMakeCache.txt" 2>/dev/null; then
  CONFIG_GATE=FAIL
fi
WHEEL_MD5=missing
CORE_MD5=missing
LIB=$(find "$REPO/python" -type f -path '*/mlx/lib/libmlx.so' -print -quit 2>/dev/null)
CORE=$(find "$REPO/python" -type f -name 'core*.so' -print -quit 2>/dev/null)
if [ -n "$LIB" ] && [ -f "$LIB" ]; then
  WHEEL_MD5=$(md5sum "$LIB" | cut -d' ' -f1)
fi
if [ -n "$CORE" ] && [ -f "$CORE" ]; then
  CORE_MD5=$(md5sum "$CORE" | cut -d' ' -f1)
fi
SYMBOL_GATE=PASS
: >"$SCAN"
for SO in "$LIB" "$CORE"; do
  if [ -n "$SO" ] && [ -f "$SO" ]; then
    echo "UNRESOLVED_SYMBOL_SCAN file=$SO" >>"$SCAN"
    nm -D --undefined-only "$SO" 2>/dev/null | c++filt | grep -E 'broadcast|concatenate_gpu|SliceUpdate' >>"$SCAN" || true
  fi
done
IMPORT_GATE=FAIL
if [ "$BUILD_RC" -eq 0 ] && [ -n "$LIB" ] && [ -n "$CORE" ]; then
  PYTHONPATH="$REPO/python:<HOME>/.venvs/mlx-rocm-p13/lib/python3.14/site-packages" <HOME>/.venvs/mlx-rocm-p13/bin/python -c 'import mlx.core as mx; print("IMPORT_GATE=PASS")' >>"$SCAN" 2>&1
  if [ "$?" -eq 0 ]; then
    IMPORT_GATE=PASS
  fi
fi
printf 'start_iso=%s\ndone_iso=%s\nelapsed_s=%s\nbuild_rc=%s\nconfig_gate=%s\nsymbol_gate=%s\nimport_gate=%s\nsource_head=%s\nwheel_md5=%s\ncore_md5=%s\nbuild_temp=%s\nbuild_cap_s=300\n' "$START_ISO" "$DONE_ISO" "$ELAPSED" "$BUILD_RC" "$CONFIG_GATE" "$SYMBOL_GATE" "$IMPORT_GATE" "$HEAD" "$WHEEL_MD5" "$CORE_MD5" "$BUILD" >"$SESSION"
printf 'R255-BUILD-DONE rc=%s config=%s symbol=%s import=%s wheel_md5=%s elapsed_s=%s\n' "$BUILD_RC" "$CONFIG_GATE" "$SYMBOL_GATE" "$IMPORT_GATE" "$WHEEL_MD5" "$ELAPSED"
exit "$BUILD_RC"
