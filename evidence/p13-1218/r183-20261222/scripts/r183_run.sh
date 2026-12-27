#!/bin/bash
set -u
export HOME=<TMP> XDG_CACHE_HOME=<TMP> TMPDIR=<TMP> PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ROCR_VISIBLE_DEVICES=0
ROOT=<TMP>/r183-run
REPO=<TMP>/r183-lane
TARGET=<TMP>/r181-target
PY=<HOME>/.venvs/mlx-rocm-p13/bin/python
PYROOT=<HOME>/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
MODEL=<HOME>/models/Phi-4-mini-instruct-q8full
PROBE=<TMP>/r183-scripts/r183_probe.py
PROFILER=<HOME>/r94-rocm/core-7.14/bin/rocprofv3
WHEEL=a88cdbbfe172c16a45470531e94c22ef
HEAD=8300edc0c4b506f6fa6a6f62ce1d7cb7eece954b
CAP_S=240
if [ -e "$ROOT" ]; then printf 'R183-ABORT output_exists\n'; exit 2; fi
mkdir -p "$ROOT/logs" "$ROOT/results" "$ROOT/traces"
START=$(date +%s)
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
SESSION=<TMP>/r183-scripts/session.log
: > "$SESSION"
log() { printf '%s\n' "$*" | tee -a "$SESSION"; }
exec 9>><HOME>/gpu.lock.1
if ! flock -n 9; then log 'R183-ABORT gpu_lock_held'; exit 4; fi
for path in "$PY" "$PROBE" "$PROFILER" "$MODEL" "$TARGET/mlx/lib/libmlx.so"; do
  [ -e "$path" ] || { log "R183-ABORT missing=$path"; exit 1; }
done
[ "$(md5sum "$TARGET/mlx/lib/libmlx.so" | cut -d' ' -f1)" = "$WHEEL" ] || { log 'R183-ABORT wheel_mismatch'; exit 1; }
[ "$(git -C "$REPO" rev-parse HEAD)" = "$HEAD" ] || { log 'R183-ABORT repo_head_mismatch'; exit 1; }
[ -z "$(git -C "$REPO" status --porcelain)" ] || { log 'R183-ABORT repo_not_clean'; exit 1; }
export PYTHONPATH="$TARGET:$PYROOT"
export R179_REPO="$REPO" R179_EXPECTED_SO_MD5="$WHEEL" MLX_ROCM_RETILE_ATTENTION=0 MLX_ROCM_QMM_PATH_TRACE=1
for name in MLX_ROCM_QMV_NO_TILED MLX_ROCM_QMV_TILE_N MLX_ROCM_QMV_6BIT_SLOW MLX_ROCM_QMM_DEQUANT_GEMM MLX_ROCM_QMM_DEQUANT_M_THRESHOLD MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES MLX_ROCM_QMM_DEQUANT_CACHE_SIZE MLX_ROCM_QMM_FUSED_UNPACK MLX_ROCM_QMM_ROW_REUSE MLX_ROCM_WMMA_QMM MLX_ROCM_LAST_POS_LOGITS MLX_ROCM_LAST_POS_DEBUG R140_PROMPT_JSON R141_PROMPT_JSON R115_TIMER_ARM FA_PROFILE; do unset "$name"; done
COMPLETED=0
FAILED=0
run_arm() {
  label=$1 regime=$2 profiled=$3
  reference=$REPO/evidence/p13-1218/r179-20261222/reference/graded-phi4-unprofiled.json
  [ "$regime" = profiled ] && reference=$REPO/evidence/p13-1218/r179-20261222/reference/graded-phi4.json
  export R179_OUTPUT_REFERENCE="$reference" R179_LABEL="$label"
  remaining=$((CAP_S - ($(date +%s) - START)))
  [ "$remaining" -gt 0 ] || { FAILED=$((FAILED+1)); printf '{"status":"ERROR","label":"%s","reason":"CAP_S"}\n' "$label" > "$ROOT/results/$label.json"; return 124; }
  arm_start=$(date +%s); arm_start_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  if [ "$profiled" = 1 ]; then
    (cd "$REPO" && timeout -k 5 "$remaining" "$PROFILER" --kernel-trace -d "$ROOT/traces/$label" -f csv -- "$PY" "$PROBE" "$MODEL" "$ROOT/results/$label.json") > "$ROOT/logs/$label.log" 2>&1
  else
    (cd "$REPO" && timeout -k 5 "$remaining" "$PY" "$PROBE" "$MODEL" "$ROOT/results/$label.json") > "$ROOT/logs/$label.log" 2>&1
  fi
  rc=$?
  arm_done=$(date +%s); arm_done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\nelapsed_s=%s\nrc=%s\nregime=%s\n' "$arm_start_iso" "$arm_start" "$arm_done_iso" "$arm_done" "$((arm_done-arm_start))" "$rc" "$regime" > "$ROOT/results/$label.env"
  if [ "$rc" -eq 0 ]; then COMPLETED=$((COMPLETED+1)); else FAILED=$((FAILED+1)); fi
  if [ ! -f "$ROOT/results/$label.json" ]; then printf '{"status":"ERROR","label":"%s","driver_rc":%s}\n' "$label" "$rc" > "$ROOT/results/$label.json"; fi
  return "$rc"
}
log "R183-CARD-START iso=$START_ISO cap_s=$CAP_S wheel_md5=$WHEEL source_head=$HEAD"
run_arm wall-a unprofiled 0; rc_a=$?
run_arm wall-b unprofiled 0; rc_b=$?
python3 - "$ROOT" wall-a wall-b <<'PY' | tee -a <TMP>/r183-scripts/session.log
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
for label in sys.argv[2:]:
 p=root/'results'/f'{label}.json'
 try:
  d=json.loads(p.read_text()); print(f"UNPROFILED-WALL arm={label} status={d.get('status')} median_ms={d.get('median_ms')} logits_sha256={d.get('output_gate',{}).get('logits_sha256')}")
 except Exception as e: print(f'UNPROFILED-WALL arm={label} status=ERROR error={type(e).__name__}')
PY
log 'PROFILER-SUPPORTED status=SUPPORTED tool=rocprofv3'
log "PROFILER-PATH path=$PROFILER"
log "PROFILER-MD5 md5=$(md5sum "$PROFILER" | cut -d' ' -f1)"
"$PROFILER" --version 2>&1 | head -20 | tee -a "$SESSION"
run_arm profiled profiled 1; rc_p=$?
DONE=$(date +%s); DONE_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
RC=0; [ "$FAILED" -eq 0 ] && [ "$COMPLETED" -eq 3 ] || RC=1
{
 printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\nelapsed_s=%s\n' "$START_ISO" "$START" "$DONE_ISO" "$DONE" "$((DONE-START))"
 printf 'rc=%s\nfailed=%s\nruns_completed=%s\nruns_requested=3\ncap_s=%s\nwheel_md5=%s\nsource_head=%s\nbuild=NOT_RUN\ndecode=FROZEN\ngpu_used=true\n' "$RC" "$FAILED" "$COMPLETED" "$CAP_S" "$WHEEL" "$HEAD"
} > "$ROOT/results/session.env"
log "R183-CARD-DONE iso=$DONE_ISO elapsed_s=$((DONE-START)) runs_completed=$COMPLETED rc=$RC"
exit "$RC"
