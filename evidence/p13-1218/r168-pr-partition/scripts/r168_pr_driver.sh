#!/bin/bash
set -u
ROOT=<HOME>/r168-pr-partition-20261222
SCRIPTS=<HOME>/r168-pr-scripts-20261222
REPO=<HOME>/r72-pr-control-20261222
TARGET=<HOME>/r72-pr-target-20261221
P13=<HOME>/.venvs/mlx-rocm-p13
PY=$P13/bin/python
PYROOT=$P13/lib/python3.14/site-packages
PROBE=$SCRIPTS/r168_pr_probe.py
ANALYZE=$SCRIPTS/r168_pr_analyze.py
PROFILER=<MODELS>/radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3
MODEL=<HOME>/models/Phi-4-mini-instruct-q8full
PROMPT=<HOME>/r141-phi4-attempt3/phi4-prompt.json
MD5=637ff91e27b1ed966bec41335bd6e674
PR_HEAD=ff7bb2589018cc079e375d65d5d44e89dc19fffc
CAP_S=180
if [ -e "$ROOT" ] && [ -n "$(find "$ROOT" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
  printf 'R168-ABORT output_dir_nonempty dir=%s\n' "$ROOT" >&2
  exit 2
fi
mkdir -p "$ROOT/raw" "$ROOT/logs" "$ROOT/results" "$ROOT/traces/profiled"
START_EPOCH=$(date +%s)
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
FAILED=0
CAP_STOPPED=0
log() { printf '%s\n' "$*" | tee -a "$ROOT/logs/driver.log"; }
finish() {
  rc=$?
  done_epoch=$(date +%s)
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  [ "$rc" -eq 0 ] || FAILED=1
  {
    printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\nelapsed_s=%s\n' "$START_ISO" "$START_EPOCH" "$done_iso" "$done_epoch" "$((done_epoch-START_EPOCH))"
    printf 'rc=%s\nfailed=%s\ncap_s=%s\ncap_stopped=%s\nwheel_md5=%s\nsource_head=%s\nbuild=NOT_RUN\ndecode=FROZEN\ngpu_used=true\nno_percentage_in_terminal=true\nlabel=CANDIDATE_DENOMINATOR_NOT_YET_GRADED\n' "$rc" "$FAILED" "$CAP_S" "$CAP_STOPPED" "$MD5" "$PR_HEAD"
  } > "$ROOT/results/session.env"
  if [ ! -f "$ROOT/terminal.md" ]; then
    printf 'STATUS: DRIVER_FAILED\nRC=%s\n' "$rc" > "$ROOT/terminal.md"
  fi
  log "R168-DONE iso=$done_iso elapsed_s=$((done_epoch-START_EPOCH)) rc=$rc cap_stopped=$CAP_STOPPED"
}
trap finish EXIT
for path in "$PY" "$PROBE" "$ANALYZE" "$PROFILER" "$MODEL" "$PROMPT" "$TARGET/mlx/lib/libmlx.so"; do
  [ -e "$path" ] || { log "R168-ABORT missing=$path"; exit 1; }
done
[ "$(md5sum "$TARGET/mlx/lib/libmlx.so" | cut -d' ' -f1)" = "$MD5" ] || { log 'R168-ABORT wheel_mismatch'; exit 1; }
[ "$(git -C "$REPO" rev-parse HEAD)" = "$PR_HEAD" ] || { log 'R168-ABORT repo_head_mismatch'; exit 1; }
[ -z "$(git -C "$REPO" status --porcelain)" ] || { log 'R168-ABORT repo_not_clean'; exit 1; }
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
unset PYTHONPATH MLX_ROCM_R159 MLX_ROCM_LAST_POS_LOGITS MLX_ROCM_LAST_POS_DEBUG MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES MLX_ROCM_QMM_DEQUANT_CACHE_SIZE FA_PROFILE R140_PROMPT_JSON R141_PROMPT_JSON R115_TIMER_ARM
ulimit -c 0
exec 9>><HOME>/gpu.lock.1
if ! flock -n 9; then log 'R168-ABORT gpu_lock_held'; exit 4; fi
printf '%s\n' 'r168-pr-partition' >&9
log "R168-START iso=$START_ISO cap_s=$CAP_S wheel_md5=$MD5 source_head=$PR_HEAD"
run_arm() {
  mode=$1
  remaining=$((CAP_S - ($(date +%s) - START_EPOCH)))
  if [ "$remaining" -le 0 ]; then CAP_STOPPED=1; log "R168-CAP-STOP mode=$mode"; return 124; fi
  logfile="$ROOT/logs/$mode.log"
  log "R168-ARM-START mode=$mode remaining_s=$remaining reps=10 cold_excluded=1"
  if [ "$mode" = profiled ]; then
    (
      cd "$REPO" || exit 1
      env PYTHONPATH="$TARGET:$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE="R168PR_$mode" R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=1 R115_TIMER_ARM=0 R140_PROMPT_JSON="$PROMPT" R141_PROMPT_JSON="$PROMPT" MLX_ROCM_RETILE_ATTENTION=0 \
        timeout "$remaining" "$PROFILER" --kernel-trace -d "$ROOT/traces/profiled" -f csv -- "$PY" "$PROBE" phi4-mini "$MODEL" "$ROOT/raw" profiled
    ) >"$logfile" 2>&1
  else
    (
      cd "$REPO" || exit 1
      env PYTHONPATH="$TARGET:$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE="R168PR_$mode" R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=1 R115_TIMER_ARM=0 R140_PROMPT_JSON="$PROMPT" R141_PROMPT_JSON="$PROMPT" MLX_ROCM_RETILE_ATTENTION=0 \
        timeout "$remaining" "$PY" "$PROBE" phi4-mini "$MODEL" "$ROOT/raw" unprofiled
    ) >"$logfile" 2>&1
  fi
  rc=$?
  if [ "$rc" -eq 124 ]; then CAP_STOPPED=1; fi
  printf '%s\n' "$rc" > "$ROOT/results/$mode.rc"
  if [ -f "$ROOT/raw/phi4-mini-$mode.json" ]; then cp "$ROOT/raw/phi4-mini-$mode.json" "$ROOT/results/$mode.json"; fi
  log "R168-ARM-DONE mode=$mode rc=$rc"
  return "$rc"
}
run_arm unprofiled
rc=$?
[ "$rc" -eq 0 ] || exit "$rc"
run_arm profiled
rc=$?
[ "$rc" -eq 0 ] || exit "$rc"
"$PY" "$ANALYZE" "$ROOT" phi4-mini profiled unprofiled "$MD5" > "$ROOT/logs/analyze.log" 2>&1
rc=$?
[ "$rc" -eq 0 ] || exit "$rc"
exit 0
