#!/bin/bash
# R33 pre-flight launcher. The timed arm is opt-in; the default run is zero-work only.
set -u
: "${R33_REPO:?}" "${R33_VENV:?}" "${R33_WHEEL:?}" "${R33_MODEL:?}" "${R33_OUT:?}" "${R33_GPU_LOCK:?}" "${R33_PROFILER:?}"
CAP_S=${R33_CAP_S:-120}
RUN_TIMED=${R33_RUN_TIMED:-0}
EXPECTED_WHEEL_MD5=${R33_EXPECTED_WHEEL_MD5:-aef874534ddce62eeff8626087e443e9}
EXPECTED_SOURCE_HEAD=${R33_EXPECTED_SOURCE_HEAD:-ebbee79cad6562c3f456848fc6cdd1610d584c94}
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROBE=${R33_PROBE:-$SCRIPT_DIR/r33_faphase_probe.py}
OUT=$R33_OUT
PY=$R33_VENV/bin/python
PYROOT=$R33_VENV/lib/python3.14/site-packages
WHEEL_SO=$R33_WHEEL/mlx/lib/libmlx.so
mkdir -p "$OUT/logs" "$OUT/results" "$OUT/traces/zero-work" "$OUT/raw/timed"
if [ -e "$OUT/results/session.env" ]; then
  printf 'R33-ABORT prior_session=%s\n' "$OUT/results/session.env"
  exit 2
fi
START_EPOCH=$(date +%s)
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
log() { printf '%s\n' "$*" | tee -a "$OUT/logs/driver.log"; }
finish() {
  rc=$?
  done_epoch=$(date +%s)
  printf 'start_epoch=%s\nstart_iso=%s\ndone_epoch=%s\ndone_iso=%s\nelapsed_s=%s\ncap_s=%s\nrc=%s\nwheel_md5=%s\nrun_timed=%s\n' "$START_EPOCH" "$START_ISO" "$done_epoch" "$(date -u -d "@$done_epoch" +%Y-%m-%dT%H:%M:%SZ)" "$((done_epoch-START_EPOCH))" "$CAP_S" "$rc" "$EXPECTED_WHEEL_MD5" "$RUN_TIMED" > "$OUT/results/session.env"
  log "R33-DRIVER-DONE rc=$rc elapsed_s=$((done_epoch-START_EPOCH)) cap_s=$CAP_S run_timed=$RUN_TIMED"
}
trap finish EXIT
export TMPDIR=/var/tmp
log "R33-DRIVER-START iso=$START_ISO cap_s=$CAP_S run_timed=$RUN_TIMED"
exec 9>>"$R33_GPU_LOCK"
if ! flock -n 9; then log 'R33-ABORT gpu_lock_held'; exit 4; fi
printf '%s\n' 'r33-faphase-preflight' >&9
for path in "$PY" "$PROBE" "$WHEEL_SO" "$R33_MODEL" "$R33_PROFILER"; do
  if [ ! -e "$path" ]; then log "R33-ABORT missing=$path"; exit 2; fi
done
actual_head=$(git -C "$R33_REPO" rev-parse HEAD)
if [ "$actual_head" != "$EXPECTED_SOURCE_HEAD" ]; then log "R33-ABORT source_head_mismatch actual=$actual_head expected=$EXPECTED_SOURCE_HEAD"; exit 2; fi
actual_md5=$(md5sum "$WHEEL_SO" | cut -d' ' -f1)
if [ "$actual_md5" != "$EXPECTED_WHEEL_MD5" ]; then log "R33-ABORT wheel_mismatch actual=$actual_md5 expected=$EXPECTED_WHEEL_MD5"; exit 2; fi
log "R33-PROVENANCE source_head=$actual_head wheel_md5=$actual_md5 profiler=$R33_PROFILER"
COMMON_ENV=(env -u R28_PHASE FA_PROFILE=1 TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0 PYTHONPATH="$R33_WHEEL:$PYROOT" R33_REPO="$R33_REPO" R33_EXPECTED_SO_MD5="$EXPECTED_WHEEL_MD5")
ZERO_CMD=("${COMMON_ENV[@]}" timeout -k 2 15 "$R33_PROFILER" --pmc OccupancyPercent MeanOccupancyPerCU --kernel-trace -d "$OUT/traces/zero-work" -f csv -- "$PY" -c 'import mlx.core as mx; a=mx.array([[1.0]*16 for _ in range(16)], dtype=mx.float32); mx.eval(mx.matmul(a,a))')
TIMED_CMD=("${COMMON_ENV[@]}" timeout "$CAP_S" "$R33_PROFILER" --pmc OccupancyPercent MeanOccupancyPerCU --kernel-trace -d "$OUT/traces/timed" -f csv -- "$PY" "$PROBE" "$R33_MODEL" "$OUT/raw/timed")
{ printf 'R33-RESOLVED ZERO-WORK COMMAND'; printf ' %q' "${ZERO_CMD[@]}"; printf '\n'; } | tee -a "$OUT/logs/driver.log"
{ printf 'R33-RESOLVED TIMED COMMAND'; printf ' %q' "${TIMED_CMD[@]}"; printf '\n'; } | tee -a "$OUT/logs/driver.log"
log "R33-RESOLVED CAP_SECONDS=$CAP_S TIMED_ARM_STARTED=false PREFLIGHT_ONLY=$([ "$RUN_TIMED" = 1 ] && printf false || printf true)"
(
  cd "$R33_REPO" || exit 1
  "${ZERO_CMD[@]}"
) >"$OUT/logs/zero-work.log" 2>&1
trial_rc=$?
trial_count=$(find "$OUT/traces/zero-work" -type f -size +0c | wc -l)
log "R33-ZERO-WORK-TRIAL-DONE rc=$trial_rc artifact_count=$trial_count"
printf 'zero_work_rc=%s\nzero_work_artifact_count=%s\n' "$trial_rc" "$trial_count" > "$OUT/results/zero-work.env"
if [ "$trial_rc" -ne 0 ] || [ "$trial_count" -eq 0 ]; then log 'R33-ZERO-WORK-TRIAL-FAIL'; exit 2; fi
if [ "$RUN_TIMED" != 1 ]; then
  log 'R33-TIMED-ARM NOT_STARTED preflight_only=true'
  printf 'timed_arm_started=false\n' > "$OUT/results/timed-arm.env"
  exit 0
fi
remaining=$((CAP_S - ($(date +%s) - START_EPOCH)))
if [ "$remaining" -le 0 ]; then log 'R33-TIMED-ARM ABORT cap_exceeded'; exit 124; fi
mkdir -p "$OUT/traces/timed"
log "R33-TIMED-ARM START iso=$(date -u +%Y-%m-%dT%H:%M:%SZ) timeout_s=$remaining"
(
  cd "$R33_REPO" || exit 1
  "${COMMON_ENV[@]}" timeout "$remaining" "$R33_PROFILER" --pmc OccupancyPercent MeanOccupancyPerCU --kernel-trace -d "$OUT/traces/timed" -f csv -- "$PY" "$PROBE" "$R33_MODEL" "$OUT/raw/timed"
) >"$OUT/logs/timed.log" 2>&1
timed_rc=$?
log "R33-TIMED-ARM DONE rc=$timed_rc iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
printf 'timed_arm_started=true\ntimed_arm_rc=%s\n' "$timed_rc" > "$OUT/results/timed-arm.env"
exit "$timed_rc"
