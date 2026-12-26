#!/bin/bash
set -u
REPO=<CAND_REPO>
BUILD=<VAR_TMP>/r454-g5-build
DEP=<DEP>
LOG=<VAR_TMP>/r454-g5-build.log
SESSION=<VAR_TMP>/r454-g5-build-session.env
SCAN=<VAR_TMP>/r454-g5-symbol-scan.txt
EXPECTED_HEAD=5708a0027ab31b2afe987d608d0153f8447451f5
EXPECTED_GENERATE=4ad7ae0aa223e98f799cccc0f0149a0f
EXPECTED_CACHE=b42ec192015b9ec61f8645eed49922f7
if [ -e "$BUILD" ]; then echo 'R454-G5-ABORT build directory already present'; exit 2; fi
exec 9>><VAR_TMP>/gpu.lock.1
if ! flock -n 9; then echo 'R454-G5-ABORT gpu lock held'; exit 4; fi
printf '%s\n' 'r454-g5-wide-float32-build' >&9
ulimit -c 0
export HOME TMPDIR=<VAR_TMP> XDG_CACHE_HOME=<VAR_TMP>/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CMAKE_BUILD_PARALLEL_LEVEL=$(nproc)
export CMAKE_ARGS='-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_PREFIX_PATH=/opt/rocm -Drocwmma_DIR=/opt/rocm/lib/cmake/rocwmma'
cd "$REPO" || exit 5
HEAD=$(git rev-parse HEAD)
DIRTY=$(git diff --name-only)
if [ "$HEAD" != "$EXPECTED_HEAD" ] || [ "$DIRTY" != 'mlx/backend/rocm/quantized/qmm.hip' ]; then printf 'R454-G5-ABORT provenance head=%s dirty=%s\n' "$HEAD" "$DIRTY"; exit 5; fi
QMM_MD5=$(md5sum mlx/backend/rocm/quantized/qmm.hip | cut -d' ' -f1)
GENERATE_MD5=$(md5sum "$DEP/mlx_lm/generate.py" | cut -d' ' -f1)
CACHE_MD5=$(md5sum "$DEP/mlx_lm/models/cache.py" | cut -d' ' -f1)
DEP_GATE=PASS
if [ "$GENERATE_MD5" != "$EXPECTED_GENERATE" ] || [ "$CACHE_MD5" != "$EXPECTED_CACHE" ]; then DEP_GATE=FAIL; fi
PYTHON="$HOME/.venvs/mlx-rocm-p13/bin/python"
SITE="$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages"
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
START_EPOCH=$(date +%s)
printf 'R454_G5_BUILD_START iso=%s source_head=%s diff_file_list=%s qmm_md5=%s dependency_gate=%s\n' "$START_ISO" "$HEAD" "$DIRTY" "$QMM_MD5" "$DEP_GATE" | tee -a "$LOG" "$SESSION"
python3 - "$REPO" >"$SCAN" 2>&1 <<'PY'
from pathlib import Path
import sys
p = Path(sys.argv[1]) / 'mlx/backend/rocm/quantized/qmm.hip'
text = p.read_text()
required = {
    'kernel_template': 'template <typename T, typename ScaleT, int GROUP_SIZE, int BITS>',
    'kernel_launch': '&rocm::qmv_wide_kernel<TT, ST, GS, BV>',
    'float32_gate': 'x.dtype() == float32',
    'float32_bit4': 'LAUNCH_QMV_WIDE_GS(float, float, 4)',
    'float32_bit8': 'LAUNCH_QMV_WIDE_GS(float, float, 8)',
}
missing = [name for name, needle in required.items() if needle not in text]
print('SYMBOL_PREFLIGHT ' + ('PASS' if not missing else 'FAIL') + ' missing=' + ','.join(missing))
print('SYMBOL_PREFLIGHT_REQUIRED ' + ','.join(required))
if missing:
    sys.exit(1)
PY
PREFLIGHT_RC=$?
cat "$SCAN" | tee -a "$LOG" "$SESSION"
if [ "$PREFLIGHT_RC" -ne 0 ] || [ "$DEP_GATE" != PASS ]; then printf 'R454_G5_BUILD_ABORT preflight_rc=%s dependency_gate=%s\n' "$PREFLIGHT_RC" "$DEP_GATE" | tee -a "$LOG" "$SESSION"; exit 5; fi
timeout 360s "$PYTHON" setup.py build_ext --inplace --build-temp "$BUILD" >>"$LOG" 2>&1
BUILD_RC=$?
DONE_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
DONE_EPOCH=$(date +%s)
ELAPSED=$((DONE_EPOCH - START_EPOCH))
CONFIG_GATE=PASS
for pattern in 'ROCm backend' 'gfx1201'; do if ! grep -q "$pattern" "$LOG"; then CONFIG_GATE=FAIL; fi; done
if ! grep -q 'MLX_BUILD_ROCM:BOOL=ON' "$BUILD/mlx.core/CMakeCache.txt" 2>/dev/null; then CONFIG_GATE=FAIL; fi
if ! grep -q 'rocwmma_DIR:UNINITIALIZED=/opt/rocm/lib/cmake/rocwmma' "$BUILD/mlx.core/CMakeCache.txt" 2>/dev/null; then CONFIG_GATE=FAIL; fi
WHEEL_MD5=missing
CORE_MD5=missing
LIB=$(find "$REPO/python" -type f -path '*/mlx/lib/libmlx.so' -print -quit 2>/dev/null)
CORE=$(find "$REPO/python" -type f -name 'core*.so' -print -quit 2>/dev/null)
if [ -n "$LIB" ] && [ -f "$LIB" ]; then WHEEL_MD5=$(md5sum "$LIB" | cut -d' ' -f1); fi
if [ -n "$CORE" ] && [ -f "$CORE" ]; then CORE_MD5=$(md5sum "$CORE" | cut -d' ' -f1); fi
BINARY_QMV_COUNT=0
if [ -n "$LIB" ] && [ -f "$LIB" ]; then BINARY_QMV_COUNT=$(nm -C "$LIB" 2>/dev/null | grep -c 'qmv_wide_kernel<float, float' || true); fi
IMPORT_GATE=FAIL
if [ "$BUILD_RC" -eq 0 ] && [ -n "$LIB" ] && [ -n "$CORE" ] && [ "$DEP_GATE" = PASS ]; then
  if PYTHONPATH="$REPO/python:$DEP:$SITE" "$PYTHON" -c 'import mlx.core as mx; import mlx_lm.generate; print("IMPORT_GATE=PASS")' >>"$SCAN" 2>&1; then IMPORT_GATE=PASS; fi
fi
printf 'start_iso=%s\ndone_iso=%s\nelapsed_s=%s\nbuild_rc=%s\nconfig_gate=%s\nsymbol_preflight=PASS\nbinary_qmv_float_symbols=%s\ndependency_gate=%s\nimport_gate=%s\nsource_head=%s\ndiff_file_list=%s\nqmm_md5=%s\nwheel_md5=%s\ncore_md5=%s\ngenerate_md5=%s\ncache_md5=%s\ndependency_root=%s\nbuild_temp=%s\nbuild_cap_s=360\n' "$START_ISO" "$DONE_ISO" "$ELAPSED" "$BUILD_RC" "$CONFIG_GATE" "$BINARY_QMV_COUNT" "$DEP_GATE" "$IMPORT_GATE" "$HEAD" "$DIRTY" "$QMM_MD5" "$WHEEL_MD5" "$CORE_MD5" "$GENERATE_MD5" "$CACHE_MD5" "$DEP" "$BUILD" >>"$SESSION"
printf 'R454_G5_BUILD_DONE start=%s done=%s elapsed_s=%s build_rc=%s config_gate=%s symbol_preflight=PASS binary_qmv_float_symbols=%s dependency_gate=%s import_gate=%s wheel_md5=%s core_md5=%s qmm_md5=%s\n' "$START_ISO" "$DONE_ISO" "$ELAPSED" "$BUILD_RC" "$CONFIG_GATE" "$BINARY_QMV_COUNT" "$DEP_GATE" "$IMPORT_GATE" "$WHEEL_MD5" "$CORE_MD5" "$QMM_MD5" | tee -a "$LOG" "$SESSION"
cat "$SCAN"
if [ "$BUILD_RC" -ne 0 ]; then exit "$BUILD_RC"; fi
if [ "$CONFIG_GATE" != PASS ] || [ "$DEP_GATE" != PASS ] || [ "$IMPORT_GATE" != PASS ]; then exit 90; fi
exit 0
