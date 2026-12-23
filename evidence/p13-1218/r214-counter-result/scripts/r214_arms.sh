#!/bin/bash
set -u
ROOT=<HOME>/tmp-r29/r214-counters
REPO=/var/tmp/r214-lane
TARGET=/var/tmp/r214-lane/python
PY=<HOME>/.venvs/mlx-rocm-p13/bin/python
PYROOT=<HOME>/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
PROBE=/var/tmp/r214-lane/evidence/p13-1218/r150-attention/scripts/r70_probe.py
PROMPT=/var/tmp/r214-lane/evidence/p13-1218/r150-attention/phi4-prompt.json
MODEL=<HOME>/models/Phi-4-mini-instruct-q8full
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
START_EPOCH=$(date +%s)
FAILED=0
RUNS=0
if [ -e "$ROOT/session.env" ]; then
  echo 'R214-ABORT prior session output present'
  exit 2
fi
mkdir -p "$ROOT/logs" "$ROOT/results" "$ROOT/raw"
exec 9>><HOME>/gpu.lock.1
if ! flock -n 9; then
  echo 'R214-ABORT gpu lock held'
  exit 4
fi
printf 'r214-unprofiled-counter-arms\n' >&9
ulimit -c 0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
export HOME=<HOME> TMPDIR=<HOME>/tmp-r29 XDG_CACHE_HOME=<HOME>/tmp-r29/cache
WHEEL_MD5=$(md5sum "$TARGET/mlx/lib/libmlx.so" | cut -d' ' -f1)
ACTUAL_HEAD=$(git -C "$REPO" rev-parse HEAD)
if [ "$WHEEL_MD5" != 523880d385c5f860c8efda097ed478b4 ] || [ "$ACTUAL_HEAD" != 8f1785fa9262f336fef1b883c75f6c234a477082 ] || [ -n "$(git -C "$REPO" status --porcelain)" ]; then
  echo 'R214-ABORT source or wheel mismatch'
  exit 5
fi
for path in "$PY" "$PROBE" "$PROMPT" "$MODEL"; do
  if [ ! -e "$path" ]; then
    echo "R214-ABORT missing=$path"
    exit 6
  fi
done
printf 'start_iso=%s\nstart_epoch=%s\nwheel_md5=%s\nsource_head=%s\nbuild=VERIFIED\ndecode=FROZEN\n' "$START_ISO" "$START_EPOCH" "$WHEEL_MD5" "$ACTUAL_HEAD" > "$ROOT/results/preflight.env"
run_arm() {
  name=$1
  candidate=$2
  remaining=$((120 - ($(date +%s) - START_EPOCH)))
  if [ "$remaining" -le 0 ]; then
    FAILED=1
    return 124
  fi
  raw="$ROOT/raw/$name"
  mkdir -p "$raw"
  arm_start=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  echo "R214-ARM-START arm=$name candidate=$candidate iso=$(date -u +%Y-%m-%dT%H:%M:%SZ) timeout_s=$remaining reps=10"
  if [ "$candidate" -eq 1 ]; then
    (cd "$REPO" && env PYTHONPATH="$TARGET:$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$WHEEL_MD5" R70_BINARY_SOURCE="R214_${name}" R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=0 R141_PROMPT_JSON="$PROMPT" MLX_ROCM_QMM_PATH_TRACE=1 MLX_ROCM_RETILE_ATTENTION=0 R214_COUNTERS=1 timeout "$remaining" "$PY" "$PROBE" phi4-mini "$MODEL" "$raw" unprofiled) > "$ROOT/logs/$name.log" 2>&1
  else
    (cd "$REPO" && env -u R214_COUNTERS -u FA_PROFILE PYTHONPATH="$TARGET:$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$WHEEL_MD5" R70_BINARY_SOURCE="R214_${name}" R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=0 R141_PROMPT_JSON="$PROMPT" MLX_ROCM_QMM_PATH_TRACE=1 MLX_ROCM_RETILE_ATTENTION=0 timeout "$remaining" "$PY" "$PROBE" phi4-mini "$MODEL" "$raw" unprofiled) > "$ROOT/logs/$name.log" 2>&1
  fi
  rc=$?
  printf '%s\n' "$rc" > "$ROOT/results/$name.rc"
  if [ -f "$raw/phi4-mini-unprofiled.json" ]; then
    cp "$raw/phi4-mini-unprofiled.json" "$ROOT/results/$name.json"
  fi
  printf 'start_iso=%s\ndone_iso=%s\nrc=%s\ncandidate=%s\ncounter_flag=%s\nwheel_md5=%s\nsource_head=%s\nrun_form=UNPROFILED_SAME_WHEEL\n' "$arm_start" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$rc" "$candidate" "$candidate" "$WHEEL_MD5" "$ACTUAL_HEAD" > "$ROOT/results/$name.env"
  RUNS=$((RUNS + 1))
  if [ "$rc" -ne 0 ]; then FAILED=1; fi
  echo "R214-ARM-DONE arm=$name candidate=$candidate iso=$(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$rc"
  return "$rc"
}
run_arm control 0 || FAILED=1
run_arm candidate 1 || FAILED=1
DONE_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
DONE_EPOCH=$(date +%s)
ELAPSED=$((DONE_EPOCH - START_EPOCH))
printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\nelapsed_s=%s\nrc=%s\nruns_completed=%s/2\nwheel_md5=%s\nsource_head=%s\nbuild=VERIFIED\nbuild_time_logged_separately=true\ndecode=FROZEN\ngpu_used=true\n' "$START_ISO" "$START_EPOCH" "$DONE_ISO" "$DONE_EPOCH" "$ELAPSED" "$FAILED" "$RUNS" "$WHEEL_MD5" "$ACTUAL_HEAD" > "$ROOT/session.env"
echo "R214-SESSION-DONE elapsed_s=$ELAPSED rc=$FAILED runs=$RUNS/2"
exit "$FAILED"
