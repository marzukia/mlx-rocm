#!/bin/bash
# R26 corrected ruler: one incremental wheel build and paired same-wheel arms.
set -u
: "${R26_REPO:?}" "${R26_VENV:?}" "${R26_OUT:?}" "${R26_TARGET:?}" "${R26_SOURCE_HEAD:?}" "${R26_MODEL:?}" "${R26_PROBE:?}" "${R26_ROUTE_GATE:?}" "${R26_GPU_LOCK:?}" "${R26_UV:?}"
CAP_S=${R26_CAP_S:-240}
export TMPDIR=/var/tmp
OUT=$R26_OUT
mkdir -p "$OUT/raw" "$OUT/results"
if [ -n "$(find "$OUT" -mindepth 1 -maxdepth 1 ! -name raw ! -name results -print -quit)" ]; then
  printf 'R26-DRIVER-ABORT output_not_empty=%s\n' "$OUT"
  exit 2
fi
if [ "${R26_REUSE_WHEEL:-0}" != "1" ] && [ -d "$R26_TARGET" ] && [ -n "$(ls -A "$R26_TARGET" 2>/dev/null)" ]; then
  printf 'R26-DRIVER-ABORT target_not_empty=%s\n' "$R26_TARGET"
  exit 2
fi
SESSION=$OUT/driver.log
START_EPOCH=$(date +%s)
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
ACTIVE_PHASE=""
log() { printf '%s\n' "$*" | tee -a "$SESSION"; }
phase_start() { ACTIVE_PHASE=$1; log "R26-PHASE-START phase=$1 iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)"; }
phase_done() { ACTIVE_PHASE=""; log "R26-PHASE-DONE phase=$1 rc=$2"; }
finish() {
  rc=$?
  if [ -n "$ACTIVE_PHASE" ]; then log "R26-PHASE-ABORT phase=$ACTIVE_PHASE rc=$rc"; fi
  log "R26-DRIVER-DONE rc=$rc elapsed_s=$(( $(date +%s) - START_EPOCH )) cap_s=$CAP_S"
}
trap finish EXIT
log "R26-DRIVER-START iso=$START_ISO cap_s=$CAP_S"
exec 9>>"$R26_GPU_LOCK"
if ! flock -n 9; then log "R26-DRIVER-ABORT gpu_lock_held"; exit 4; fi
printf '%s\n' 'r26-corrected-prefill-ruler' >&9
actual_head=$(git -C "$R26_REPO" rev-parse HEAD)
if [ "$actual_head" != "$R26_SOURCE_HEAD" ]; then
  log "R26-DRIVER-ABORT source_head_mismatch actual=$actual_head expected=$R26_SOURCE_HEAD"
  exit 2
fi
for path in "$R26_VENV/bin/python" "$R26_PROBE" "$R26_ROUTE_GATE" "$R26_MODEL" "$R26_UV"; do
  if [ ! -e "$path" ]; then log "R26-DRIVER-ABORT missing=$path"; exit 2; fi
done
remaining() { echo $((CAP_S - ( $(date +%s) - START_EPOCH ))); }
require_time() { if [ "$(remaining)" -le 0 ]; then log "R26-DRIVER-ABORT cap_exceeded"; exit 124; fi; }
{
  echo "R26-SOURCE-HEAD $actual_head"
  echo "R26-PROBE-MD5 $(md5sum "$R26_PROBE" | cut -d' ' -f1)"
  echo "R26-ROUTE-GATE-MD5 $(md5sum "$R26_ROUTE_GATE" | cut -d' ' -f1)"
  echo "R26-CAP-S $CAP_S"
} >> "$SESSION"
# Hash the temporary instrument inputs without leaving a patch artifact in the repo.
md5sum \
  "$R26_REPO/mlx/backend/rocm/eval.cpp" \
  "$R26_REPO/mlx/backend/rocm/device.cpp" \
  "$R26_REPO/mlx/backend/rocm/device.h" \
  "$R26_REPO/mlx/backend/rocm/jit_module.h" \
  "$R26_REPO/mlx/backend/rocm/gemms/hipblaslt_gemm.cpp" \
  "$R26_REPO/mlx/backend/rocm/quantized/qmm.hip" \
  "$R26_REPO/mlx/backend/rocm/r26_instrument.h" > "$OUT/instrument-files.md5"
instrument_diff_sha=$(git -C "$R26_REPO" diff | sha256sum | cut -d' ' -f1)
echo "R26-INSTRUMENT-DIFF-SHA256 $instrument_diff_sha" >> "$SESSION"
python3 "$R26_REPO/evidence/p13-1218/r26_pointer_gate.py" > "$OUT/pointer-gate-dry-run.log" 2>&1
pointer_dry_rc=$?
cat "$OUT/pointer-gate-dry-run.log" | tee -a "$SESSION"
if [ "$pointer_dry_rc" -ne 0 ]; then log "R26-POINTER-DRY-RUN-FAIL rc=$pointer_dry_rc"; exit "$pointer_dry_rc"; fi
phase_start build
require_time
if [ "${R26_REUSE_WHEEL:-0}" = "1" ]; then
  TARGET_SO=$R26_TARGET/mlx/lib/libmlx.so
  if [ ! -f "$TARGET_SO" ]; then phase_done build 2; log "R26-BUILD-FAIL missing_reused_target_so"; exit 2; fi
  TARGET_MD5=$(md5sum "$TARGET_SO" | cut -d' ' -f1)
  if [ -n "${R26_PRIOR_BUILD_LOG:-}" ]; then cp "$R26_PRIOR_BUILD_LOG" "$OUT/build.log"; fi
  log "R26-BUILD-REUSE target_md5=$TARGET_MD5 source_head=$actual_head prior_build_log=${R26_PRIOR_BUILD_LOG:-none}"
  phase_done build 0
else
  BUILD_TIMEOUT=$(remaining)
  CMAKE_ARGS='-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DMLX_BUILD_PYTHON_BINDINGS=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm' \
    timeout "$BUILD_TIMEOUT" "$R26_UV" pip install --python "$R26_VENV/bin/python" --no-deps --reinstall --target "$R26_TARGET" "$R26_REPO" >"$OUT/build.log" 2>&1
  build_rc=$?
  if [ "$build_rc" -ne 0 ]; then phase_done build "$build_rc"; log "R26-BUILD-FAIL rc=$build_rc see=build.log"; exit "$build_rc"; fi
  TARGET_SO=$R26_TARGET/mlx/lib/libmlx.so
  if [ ! -f "$TARGET_SO" ]; then phase_done build 2; log "R26-BUILD-FAIL missing_target_so"; exit 2; fi
  TARGET_MD5=$(md5sum "$TARGET_SO" | cut -d' ' -f1)
  log "R26-BUILD-DONE target_md5=$TARGET_MD5 source_head=$actual_head"
  phase_done build 0
fi
phase_start run
require_time
RUN_TIMEOUT=$(remaining)
PYROOT=$R26_VENV/lib/python3.14/site-packages
PY=$R26_VENV/bin/python
(
  cd "$R26_REPO" || exit 1
  env -u MLX_ROCM_LAST_POS_LOGITS -u MLX_ROCM_LAST_POS_DEBUG -u MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES -u MLX_ROCM_QMM_DEQUANT_CACHE_SIZE \
    TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0 \
    PYTHONPATH="$R26_TARGET:$PYROOT" R26_REPO="$R26_REPO" R26_EXPECTED_SO_MD5="$TARGET_MD5" \
    MLX_ROCM_RETILE_ATTENTION=0 MLX_ROCM_R159=1 MLX_ROCM_ATTENTION_KEY_TILE_128=0 MLX_ROCM_ATTENTION_M128=0 MLX_ROCM_ATTENTION_SPLIT_KEY=0 \
    timeout "$RUN_TIMEOUT" "$PY" "$R26_PROBE" "$R26_MODEL" "$OUT/raw"
) >"$OUT/raw/probe.log" 2>&1
run_rc=$?
phase_done run "$run_rc"
# Grep only the new instrument block and its call sites; output-gate mx.eval is outside the instrument.
{
  grep -n 'mlx_r26_' \
    "$R26_REPO/mlx/backend/rocm/eval.cpp" \
    "$R26_REPO/mlx/backend/rocm/device.cpp" \
    "$R26_REPO/mlx/backend/rocm/jit_module.h" \
    "$R26_REPO/mlx/backend/rocm/gemms/hipblaslt_gemm.cpp" \
    "$R26_REPO/mlx/backend/rocm/quantized/qmm.hip" || true
  awk '/constexpr size_t R26_CAPACITY/{show=1} show{print} /namespace mlx::core::gpu/{show=0}' "$R26_REPO/mlx/backend/rocm/eval.cpp"
} > "$OUT/no-sync-call-sites.txt"
if grep -nE 'hipDeviceSynchronize|hipStreamSynchronize|cudaDeviceSynchronize|cudaStreamSynchronize|synchronize\(|mx\.eval' "$OUT/no-sync-call-sites.txt" > "$OUT/no-sync-hits.txt"; then
  log "R26-NO-SYNC-GREP hits=$(wc -l < "$OUT/no-sync-hits.txt")"
  [ "$run_rc" -ne 0 ] || run_rc=3
else
  log "R26-NO-SYNC-GREP hits=0"
  : > "$OUT/no-sync-hits.txt"
fi
printf '%s\n' "wheel_md5=$TARGET_MD5" "source_head=$actual_head" "MLX_ROCM_RETILE_ATTENTION=0" "MLX_ROCM_R159=1" "MLX_ROCM_ATTENTION_KEY_TILE_128=0" "MLX_ROCM_ATTENTION_M128=0" "MLX_ROCM_ATTENTION_SPLIT_KEY=0" > "$OUT/results/run.env"
python3 "$R26_ROUTE_GATE" --arm-log "$OUT/raw/probe.log" --arm-env "$OUT/results/run.env" --flag MLX_ROCM_ATTENTION_SPLIT_KEY --flag-value 0 --require-route wmma-layout --output "$OUT/route-presence.json" > "$OUT/results/route-presence.stdout" 2>&1
route_rc=$?
if [ "$route_rc" -ne 0 ]; then log "R26-ROUTE-FAIL rc=$route_rc"; [ "$run_rc" -ne 0 ] || run_rc=$route_rc; fi
python3 - "$OUT" "$R26_REPO" "$TARGET_SO" "$actual_head" "$instrument_diff_sha" <<'PY'
import hashlib
import json
import sys
from pathlib import Path
out, repo, so, head, instrument_diff = sys.argv[1:]
out = Path(out)
def md5(path):
    h = hashlib.md5()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()
files = ['build.log', 'instrument-files.md5', 'pointer-gate-dry-run.log', 'raw/probe.log', 'raw/results.json', 'raw/per-site-table.json', 'raw/per-site-table.md', 'no-sync-call-sites.txt', 'no-sync-hits.txt', 'route-presence.json', 'results/run.env']
lines = ['# R26 corrected prefill dispatch ruler manifest', f'source_head={head}', f'instrument_diff_sha256={instrument_diff}', f'instrumented_wheel_md5={md5(so)}']
for name in files:
    path = out / name
    if path.exists():
        lines.append(f'{md5(path)}  {name}')
for path in sorted((out / 'raw').glob('instrumented-*.dump')):
    lines.append(f'{md5(path)}  {path.relative_to(out)}')
for path in sorted((out / 'raw').glob('engine-stats-*.txt')):
    lines.append(f'{md5(path)}  {path.relative_to(out)}')
(out / 'MANIFEST.md').write_text('\n'.join(lines) + '\n')
result_path = out / 'raw/results.json'
if result_path.exists():
    result = json.loads(result_path.read_text())
    (out / 'results/summary.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
PY
log "R26-MANIFEST-DONE"
exit "$run_rc"
