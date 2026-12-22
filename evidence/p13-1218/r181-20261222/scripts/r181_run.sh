#!/bin/bash
set -u
export HOME=/var/tmp XDG_CACHE_HOME=/var/tmp TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ROCR_VISIBLE_DEVICES=0
ROOT=/var/tmp/r181-20261222
REPO=/var/tmp/r181-lane
TARGET=/var/tmp/r181-target
PY=<HOME>/.venvs/mlx-rocm-p13/bin/python
PYROOT=<HOME>/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
MODEL=<HOME>/models/Phi-4-mini-instruct-q8full
PROBE=/var/tmp/r181-scripts/r179_probe.py
REFERENCE=$REPO/evidence/p13-1218/r179-20261222/reference/graded-phi4-unprofiled.json
WHEEL=a88cdbbfe172c16a45470531e94c22ef
HEAD=4149b57fe13e6d1d4c5fc95b1d0b39acdf3b0277
CAP_S=360
if [ -e "$ROOT" ]; then
  echo "R181-RUN-ABORT output_exists" >&2
  exit 2
fi
mkdir -p "$ROOT/logs" "$ROOT/results"
START_EPOCH=$(awk -F= '/^start_epoch=/{print $2}' /var/tmp/r181-build/build.env)
START_ISO=$(awk -F= '/^start_iso=/{print $2}' /var/tmp/r181-build/build.env)
BUILD_ELAPSED=$(awk -F= '/^elapsed_s=/{print $2}' /var/tmp/r181-build/build.env)
RUN_START=$(date +%s)
exec 9>><HOME>/gpu.lock.1
if ! flock -n 9; then
  echo "R181-RUN-ABORT gpu_lock_held" >&2
  exit 4
fi
log() { printf '%s\n' "$*" | tee -a "$ROOT/logs/driver.log"; }
log "R181-SESSION-START iso=$START_ISO build_start_epoch=$START_EPOCH cap_s=$CAP_S wheel_md5=$WHEEL source_head=$HEAD"
log "R181-RUN-START iso=$(date -u +%Y-%m-%dT%H:%M:%SZ) build_elapsed_s=$BUILD_ELAPSED"
FAILED=0
CAP_STOPPED=0
COMPLETED=0
for name in \
  MLX_ROCM_QMV_NO_TILED MLX_ROCM_QMV_TILE_N MLX_ROCM_QMV_6BIT_SLOW \
  MLX_ROCM_QMM_DEQUANT_GEMM MLX_ROCM_QMM_DEQUANT_M_THRESHOLD \
  MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES MLX_ROCM_QMM_DEQUANT_CACHE_SIZE \
  MLX_ROCM_QMM_FUSED_UNPACK MLX_ROCM_QMM_ROW_REUSE MLX_ROCM_WMMA_QMM \
  MLX_ROCM_LAST_POS_LOGITS MLX_ROCM_LAST_POS_DEBUG R140_PROMPT_JSON R141_PROMPT_JSON \
  R115_TIMER_ARM FA_PROFILE; do
  unset "$name"
done
export PYTHONPATH="$TARGET:$PYROOT"
export R179_REPO="$REPO" R179_EXPECTED_SO_MD5="$WHEEL" R179_OUTPUT_REFERENCE="$REFERENCE"
export MLX_ROCM_RETILE_ATTENTION=0 MLX_ROCM_QMM_PATH_TRACE=1
run_arm() {
  session=$1
  flag=$2
  label=$session-$flag
  remaining=$((CAP_S - ($(date +%s) - START_EPOCH)))
  if [ "$remaining" -le 0 ]; then
    CAP_STOPPED=1
    log "R181-CAP-STOP label=$label"
    return 124
  fi
  if [ "$flag" = on ]; then flag_value=1; else flag_value=0; fi
  export R179_LABEL="$label" R179_FLAG_ON="$flag_value" MLX_ROCM_QMV_USE_WARP="$flag_value"
  log "R181-ARM-START label=$label selector=$flag wheel_md5=$WHEEL reps=5 remaining_s=$remaining"
  (
    cd "$REPO" || exit 1
    timeout -k 5 "$remaining" "$PY" "$PROBE" "$MODEL" "$ROOT/results/$label.json"
  ) >"$ROOT/logs/$label.log" 2>&1
  rc=$?
  if [ "$rc" -eq 124 ]; then CAP_STOPPED=1; fi
  if [ ! -f "$ROOT/results/$label.json" ]; then
    printf '{"status":"ERROR","label":"%s","complete":false,"driver_rc":%s}\n' "$label" "$rc" >"$ROOT/results/$label.json"
  fi
  if [ "$rc" -eq 0 ]; then COMPLETED=$((COMPLETED+1)); else FAILED=$((FAILED+1)); fi
  log "R181-ARM-DONE label=$label rc=$rc remaining_s=$remaining"
  return "$rc"
}
run_arm session1 off
run_arm session1 on
run_arm session2 on
run_arm session2 off
DONE=$(date +%s)
DONE_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
ELAPSED=$((DONE-START_EPOCH))
RUN_ELAPSED=$((DONE-RUN_START))
RC=0
if [ "$FAILED" -ne 0 ] || [ "$COMPLETED" -ne 4 ]; then RC=1; fi
{
  printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\nelapsed_s=%s\n' "$START_ISO" "$START_EPOCH" "$DONE_ISO" "$DONE" "$ELAPSED"
  printf 'run_start_iso=%s\nrun_elapsed_s=%s\nbuild_elapsed_s=%s\n' "$(date -u -d "@$RUN_START" +%Y-%m-%dT%H:%M:%SZ)" "$RUN_ELAPSED" "$BUILD_ELAPSED"
  printf 'rc=%s\nfailed=%s\ncap_s=%s\ncap_stopped=%s\ntimed_runs_completed=%s\n' "$RC" "$FAILED" "$CAP_S" "$CAP_STOPPED" "$COMPLETED"
  printf 'wheel_md5=%s\nsource_head=%s\nbuild=COMPLETED\ndecode=FROZEN\ngpu_used=true\n' "$WHEEL" "$HEAD"
} >"$ROOT/results/session.env"
log "R181-SESSION-DONE iso=$DONE_ISO elapsed_s=$ELAPSED run_elapsed_s=$RUN_ELAPSED rc=$RC completed=$COMPLETED cap_stopped=$CAP_STOPPED"
exit "$RC"
