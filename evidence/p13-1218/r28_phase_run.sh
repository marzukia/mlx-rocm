#!/bin/bash
# R28 final named-defect driver: zero-work trial, build/reuse, two arms.
set -u
: "${R28_REPO:?}" "${R28_VENV:?}" "${R28_OUT:?}" "${R28_TARGET:?}" "${R28_SOURCE_HEAD:?}" "${R28_MODEL:?}" "${R28_PROBE:?}" "${R28_ANALYZER:?}" "${R28_GPU_LOCK:?}" "${R28_UV:?}" "${R28_PROFILER:?}"
CAP_S=${R28_CAP_S:-120}
ATTEMPT=${R28_ATTEMPT:-1}
export TMPDIR=/var/tmp
OUT=$R28_OUT
mkdir -p "$OUT/raw" "$OUT/logs" "$OUT/results" "$OUT/traces"
SESSION=$OUT/driver.log
START_EPOCH=$(date +%s)
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
DONE_WRITTEN=0
log() { printf '%s\n' "$*" | tee -a "$SESSION"; }
remaining() { echo $((CAP_S - ($(date +%s) - START_EPOCH))); }
write_driver_env() {
  local rc=$1 done_epoch
  done_epoch=$(date +%s)
  printf 'start_epoch=%s\nstart_iso=%s\ndone_epoch=%s\ndone_iso=%s\nelapsed_s=%s\ncap_s=%s\nrc=%s\n' "$START_EPOCH" "$START_ISO" "$done_epoch" "$(date -u -d "@$done_epoch" +%Y-%m-%dT%H:%M:%SZ)" "$((done_epoch-START_EPOCH))" "$CAP_S" "$rc" > "$OUT/results/driver.env"
  printf 'R28-DRIVER-DONE rc=%s elapsed_s=%s cap_s=%s\n' "$rc" "$((done_epoch-START_EPOCH))" "$CAP_S" | tee -a "$SESSION"
}
finish() {
  local rc=$?
  if [ "$DONE_WRITTEN" -eq 0 ]; then write_driver_env "$rc"; DONE_WRITTEN=1; fi
  python3 - "$OUT" <<'PY'
from pathlib import Path
import hashlib
import sys
root = Path(sys.argv[1])
excluded = {"MANIFEST.md", "MD5SUMS", "path-scan.json", "FILE-COUNT.txt"}
files = sorted(path for path in root.rglob("*") if path.is_file() and path.name not in excluded)
lines = [f"{hashlib.md5(path.read_bytes()).hexdigest()}  {path.relative_to(root)}" for path in files]
(root / "MD5SUMS").write_text("\n".join(lines) + "\n")
(root / "FILE-COUNT.txt").write_text(f"{len(lines)} digested files; {len(lines)+4} files including manifest outputs\n")
(root / "MANIFEST.md").write_text("# R28 phase measurement manifest\n\n" + "\n".join(lines) + "\n")
PY
}
trap finish EXIT
printf 'attempt=%s\n' "$ATTEMPT" > "$OUT/results/attempt.env"
if [ -n "$(find "$OUT" -mindepth 1 -maxdepth 1 ! -name raw ! -name logs ! -name results ! -name traces ! -name driver.log -print -quit)" ]; then
  log "R28-DRIVER-ABORT output_not_empty=$OUT"
  exit 2
fi
if [ "${R28_REUSE_WHEEL:-0}" != "1" ] && [ -d "$R28_TARGET" ] && [ -n "$(ls -A "$R28_TARGET" 2>/dev/null)" ]; then
  log "R28-DRIVER-ABORT target_not_empty=$R28_TARGET"
  exit 2
fi
log "R28-DRIVER-START iso=$START_ISO cap_s=$CAP_S attempt=$ATTEMPT"
exec 9>>"$R28_GPU_LOCK"
if ! flock -n 9; then log "R28-DRIVER-ABORT gpu_lock_held"; exit 4; fi
printf '%s\n' 'r28-phase-mechanism' >&9
actual_head=$(git -C "$R28_REPO" rev-parse HEAD)
if [ "$actual_head" != "$R28_SOURCE_HEAD" ]; then log "R28-DRIVER-ABORT source_head_mismatch actual=$actual_head expected=$R28_SOURCE_HEAD"; exit 2; fi
PYROOT=$R28_VENV/lib/python3.14/site-packages
PY=$R28_VENV/bin/python
for path in "$PY" "$R28_PROBE" "$R28_ANALYZER" "$R28_MODEL" "$R28_UV" "$R28_PROFILER"; do
  if [ ! -e "$path" ]; then log "R28-DRIVER-ABORT missing=$path"; exit 2; fi
done
SOURCE_MD5=$(md5sum "$R28_REPO/mlx/backend/rocm/flash_attention_wmma.hip" | cut -d' ' -f1)
DIFF_SHA=$(git -C "$R28_REPO" diff | sha256sum | cut -d' ' -f1)
log "R28-INSTRUMENT-SOURCE-MD5 $SOURCE_MD5"
log "R28-INSTRUMENT-DIFF-SHA256 $DIFF_SHA"
log "R28-RESOLVED build=\"$R28_UV pip install --python $PY --no-deps --reinstall --target $R28_TARGET $R28_REPO\""
log "R28-RESOLVED profiler=\"$R28_PROFILER --pmc OccupancyPercent MeanOccupancyPerCU --kernel-trace -d $OUT/traces/<arm> -f csv -- <arm environment> $PY $R28_PROBE $R28_MODEL <arm> $OUT/raw/<arm>\""
python3 "$R28_ANALYZER" --self-test 2>&1 | tee -a "$SESSION"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then log "R28-PLANTED-CASE-FAIL"; exit 2; fi
TRIAL=$OUT/traces/zero-work
mkdir -p "$TRIAL"
log "R28-ZERO-WORK-TRIAL-START iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
(
  cd "$R28_REPO" || exit 1
  env TMPDIR=/var/tmp PYTHONPATH="$PYROOT${R28_DEPS:+:$R28_DEPS}" \
    timeout -k 2 15 "$R28_PROFILER" --pmc OccupancyPercent MeanOccupancyPerCU --kernel-trace -d "$TRIAL" -f csv -- \
    "$PY" -c 'import mlx.core as mx; a=mx.array([[1.0]*16 for _ in range(16)], dtype=mx.float32); mx.eval(mx.matmul(a,a))'
) >"$OUT/logs/zero-work.log" 2>&1
trial_rc=$?
trial_count=$(find "$TRIAL" -type f -size +0c | wc -l)
log "R28-ZERO-WORK-TRIAL-DONE rc=$trial_rc artifact_count=$trial_count"
if [ "$trial_rc" -ne 0 ] || [ "$trial_count" -eq 0 ]; then log "R28-ZERO-WORK-TRIAL-FAIL"; exit 2; fi
if [ "${R28_REUSE_WHEEL:-0}" = "1" ]; then
  TARGET_SO=$R28_TARGET/mlx/lib/libmlx.so
  if [ ! -f "$TARGET_SO" ]; then log "R28-BUILD-FAIL missing_reused_target_so"; exit 2; fi
  TARGET_MD5=$(md5sum "$TARGET_SO" | cut -d' ' -f1)
  log "R28-BUILD-REUSE target_md5=$TARGET_MD5 source_head=$actual_head"
else
  log "R28-BUILD-START iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  BUILD_TIMEOUT=$(remaining)
  if [ "$BUILD_TIMEOUT" -le 0 ]; then log "R28-BUILD-ABORT cap_exceeded"; exit 124; fi
  CMAKE_ARGS='-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DMLX_BUILD_PYTHON_BINDINGS=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm'
  CMAKE_ARGS="$CMAKE_ARGS" timeout "$BUILD_TIMEOUT" "$R28_UV" pip install --python "$PY" --no-deps --reinstall --target "$R28_TARGET" "$R28_REPO" >"$OUT/build.log" 2>&1
  build_rc=$?
  if [ "$build_rc" -ne 0 ]; then log "R28-BUILD-FAIL rc=$build_rc"; exit "$build_rc"; fi
  TARGET_SO=$R28_TARGET/mlx/lib/libmlx.so
  if [ ! -f "$TARGET_SO" ]; then log "R28-BUILD-FAIL missing_target_so"; exit 2; fi
  TARGET_MD5=$(md5sum "$TARGET_SO" | cut -d' ' -f1)
  log "R28-BUILD-DONE target_md5=$TARGET_MD5 source_head=$actual_head"
fi
run_arm() {
  local label=$1 phase_array=() run_rc remaining_s
  if [ "$label" = instrumented ]; then phase_array=(R28_PHASE=1); else phase_array=(-u R28_PHASE); fi
  remaining_s=$(remaining)
  if [ "$remaining_s" -le 0 ]; then log "R28-RUN-ABORT label=$label cap_exceeded"; return 124; fi
  mkdir -p "$OUT/raw/$label" "$OUT/traces/$label"
  log "R28-PHASE-START phase=$label iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  (
    cd "$R28_REPO" || exit 1
    env -u FA_PROFILE -u MLX_ROCM_DEQUANT_F32_PIN "${phase_array[@]}" \
      TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0 \
      PYTHONPATH="$R28_TARGET:$PYROOT${R28_DEPS:+:$R28_DEPS}" R28_REPO="$R28_REPO" R28_EXPECTED_SO_MD5="$TARGET_MD5" R28_REPS=3 \
      MLX_ROCM_RETILE_ATTENTION=0 MLX_ROCM_R159=1 MLX_ROCM_ATTENTION_KEY_TILE_128=0 MLX_ROCM_ATTENTION_M128=0 MLX_ROCM_ATTENTION_SPLIT_KEY=0 \
      timeout "$remaining_s" "$R28_PROFILER" --pmc OccupancyPercent MeanOccupancyPerCU --kernel-trace -d "$OUT/traces/$label" -f csv -- \
      env -u FA_PROFILE -u MLX_ROCM_DEQUANT_F32_PIN "${phase_array[@]}" \
      TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0 \
      PYTHONPATH="$R28_TARGET:$PYROOT${R28_DEPS:+:$R28_DEPS}" R28_REPO="$R28_REPO" R28_EXPECTED_SO_MD5="$TARGET_MD5" R28_REPS=3 \
      MLX_ROCM_RETILE_ATTENTION=0 MLX_ROCM_R159=1 MLX_ROCM_ATTENTION_KEY_TILE_128=0 MLX_ROCM_ATTENTION_M128=0 MLX_ROCM_ATTENTION_SPLIT_KEY=0 \
      "$PY" "$R28_PROBE" "$R28_MODEL" "$label" "$OUT/raw/$label"
  ) >"$OUT/logs/$label.log" 2>&1
  run_rc=$?
  log "R28-PHASE-DONE phase=$label rc=$run_rc iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  return "$run_rc"
}
run_arm control || exit $?
run_arm instrumented || exit $?
printf 'arms_done=1\n' > "$OUT/results/arms.env"
python3 "$R28_ANALYZER" "$OUT" >"$OUT/results/analysis.log" 2>&1
analyze_rc=$?
log "R28-ANALYZE rc=$analyze_rc"
exit "$analyze_rc"
