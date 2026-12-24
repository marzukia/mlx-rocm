#!/bin/bash
set -u
: "${R23_REPO:?}" "${R23_VENV:?}" "${R23_OUT:?}" "${R23_TARGET:?}" "${R23_SOURCE_HEAD:?}" "${R23_MODEL:?}" "${R23_DEPS:?}" "${R23_UV:?}" "${R23_PROBE:?}" "${R23_ROUTE_GATE:?}" "${R23_GPU_LOCK:?}"
CAP_S=${R23_CAP_S:-240}
export TMPDIR=/var/tmp
OUT=$R23_OUT
mkdir -p "$OUT/raw" "$OUT/results"
if [ -n "$(find "$OUT" -mindepth 1 -maxdepth 1 ! -name raw ! -name results -print -quit)" ]; then
  printf 'R23-DRIVER-ABORT output_not_empty=%s\n' "$OUT"
  exit 2
fi
SESSION=$OUT/driver.log
START_EPOCH=$(date +%s)
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
ACTIVE_PHASE=""
log() { printf '%s\n' "$*" | tee -a "$SESSION"; }
phase_start() { ACTIVE_PHASE=$1; log "R23-PHASE-START phase=$1 iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)"; }
phase_done() { log "R23-PHASE-DONE phase=$1 rc=$2"; ACTIVE_PHASE=""; }
finish() {
  rc=$?
  flock -u 9 2>/dev/null || true
  if [ -n "$ACTIVE_PHASE" ]; then
    log "R23-PHASE-ABORT phase=$ACTIVE_PHASE rc=$rc"
  fi
  log "R23-DRIVER-DONE rc=$rc elapsed_s=$(( $(date +%s) - START_EPOCH )) cap_s=$CAP_S"
}
trap finish EXIT
log "R23-DRIVER-START iso=$START_ISO cap_s=$CAP_S"
exec 9>>"$R23_GPU_LOCK"
if ! flock -n 9; then
  log "R23-DRIVER-ABORT gpu_lock_held"
  exit 4
fi
printf '%s\n' 'r23-prefill-ruler' >&9
actual_head=$(git -C "$R23_REPO" rev-parse HEAD)
if [ "$actual_head" != "$R23_SOURCE_HEAD" ]; then
  log "R23-DRIVER-ABORT source_head_mismatch actual=$actual_head expected=$R23_SOURCE_HEAD"
  exit 2
fi
for path in "$R23_VENV/bin/python" "$R23_PROBE" "$R23_ROUTE_GATE" "$R23_MODEL"; do
  if [ ! -e "$path" ]; then
    log "R23-DRIVER-ABORT missing=$path"
    exit 2
  fi
done
remaining() { echo $((CAP_S - ( $(date +%s) - START_EPOCH ))); }
require_time() {
  if [ "$(remaining)" -le 0 ]; then
    log "R23-DRIVER-ABORT cap_exceeded"
    exit 124
  fi
}
phase_start build
require_time
BUILD_TIMEOUT=$(remaining)
CMAKE_ARGS='-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DMLX_BUILD_PYTHON_BINDINGS=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm' \
  timeout "$BUILD_TIMEOUT" "$R23_UV" pip install --python "$R23_VENV/bin/python" --no-deps --reinstall --target "$R23_TARGET" "$R23_REPO" >"$OUT/build.log" 2>&1
build_rc=$?
if [ "$build_rc" -ne 0 ]; then
  phase_done build "$build_rc"
  log "R23-BUILD-FAIL rc=$build_rc see=build.log"
  exit "$build_rc"
fi
TARGET_SO=$R23_TARGET/mlx/lib/libmlx.so
if [ ! -f "$TARGET_SO" ]; then
  phase_done build 2
  log "R23-BUILD-FAIL missing_target_so"
  exit 2
fi
TARGET_MD5=$(md5sum "$TARGET_SO" | cut -d' ' -f1)
log "R23-BUILD-DONE target_md5=$TARGET_MD5 source_head=$actual_head"
phase_done build 0
phase_start run
require_time
RUN_TIMEOUT=$(remaining)
PYROOT=$R23_VENV/lib/python3.14/site-packages
PY=$R23_VENV/bin/python
(
  cd "$R23_REPO" || exit 1
  env -u MLX_ROCM_LAST_POS_LOGITS -u MLX_ROCM_LAST_POS_DEBUG -u MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES -u MLX_ROCM_QMM_DEQUANT_CACHE_SIZE \
    TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0 \
    PYTHONPATH="$R23_TARGET:$PYROOT:$R23_DEPS" \
    R23_REPO="$R23_REPO" R23_EXPECTED_SO_MD5="$TARGET_MD5" \
    MLX_ROCM_RETILE_ATTENTION=0 MLX_ROCM_R159=1 MLX_ROCM_ATTENTION_KEY_TILE_128=0 MLX_ROCM_ATTENTION_M128=0 MLX_ROCM_ATTENTION_SPLIT_KEY=1 \
    timeout "$RUN_TIMEOUT" "$PY" "$R23_PROBE" "$R23_MODEL" "$OUT/raw"
) >"$OUT/raw/probe.log" 2>&1
run_rc=$?
phase_done run "$run_rc"
printf '%s\n' 'MLX_ROCM_ATTENTION_SPLIT_KEY=1' >"$OUT/results/run.env"
python3 "$R23_ROUTE_GATE" --arm-log "$OUT/raw/probe.log" --arm-env "$OUT/results/run.env" --flag MLX_ROCM_ATTENTION_SPLIT_KEY --flag-value 1 --require-route wmma-layout --output "$OUT/route-presence.json" >"$OUT/results/route-presence.stdout" 2>&1
route_rc=$?
if [ "$route_rc" -ne 0 ]; then
  log "R23-ROUTE-FAIL rc=$route_rc"
  [ "$run_rc" -ne 0 ] || run_rc=$route_rc
fi
python3 - "$OUT" "$R23_REPO" "$TARGET_SO" "$actual_head" <<'PY'
import hashlib
import json
import sys
from pathlib import Path
out, repo, so, head = sys.argv[1:]
out = Path(out)
def md5(path):
    h = hashlib.md5()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()
files = ['build.log', 'raw/probe.log', 'raw/instrumented.dump', 'raw/results.json', 'route-presence.json']
lines = ['# R23 prefill dispatch ruler manifest', f'source_head={head}', f'instrumented_wheel_md5={md5(so)}']
for name in files:
    path = out / name
    if path.exists():
        lines.append(f'{md5(path)}  {name}')
(out / 'MANIFEST.md').write_text('\n'.join(lines) + '\n')
result_path = out / 'raw/results.json'
if result_path.exists():
    result = json.loads(result_path.read_text())
    (out / 'results/summary.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
PY
log "R23-MANIFEST-DONE"
exit "$run_rc"
