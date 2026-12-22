#!/bin/bash
set -u
ROOT=/var/tmp/r212-shipped-ff7bb258
REPO=<HOME>/r72-pr-control-20261222
TARGET=<HOME>/r72-pr-target-20261221
PY=<HOME>/.venvs/mlx-rocm-p13/bin/python
PYROOT=<HOME>/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
PROFILER=/models/radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3
PROBE=/var/tmp/r211-lane/evidence/p13-1218/r150-attention/scripts/r70_probe.py
PROMPT=/var/tmp/r211-lane/evidence/p13-1218/r150-attention/phi4-prompt.json
MODEL=<HOME>/models/Phi-4-mini-instruct-q8full
CAP_S=120
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
START_EPOCH=$(date +%s)
FAILED=0
RUNS=0
if [ -e "$ROOT/session.env" ]; then
  echo 'R212-ABORT prior session output present'
  exit 2
fi
mkdir -p "$ROOT/logs" "$ROOT/results" "$ROOT/raw" "$ROOT/traces"
exec 9>><HOME>/gpu.lock.1
if ! flock -n 9; then
  echo 'R212-ABORT gpu lock held'
  exit 4
fi
printf 'r212-shipped-profiled-capture\n' >&9
ulimit -c 0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
WHEEL_MD5=$(md5sum "$TARGET/mlx/lib/libmlx.so" | cut -d' ' -f1)
PROFILER_MD5=$(md5sum "$PROFILER" | cut -d' ' -f1)
ACTUAL_HEAD=$(git -C "$REPO" rev-parse HEAD)
if [ "$WHEEL_MD5" != 637ff91e27b1ed966bec41335bd6e674 ] || [ "$ACTUAL_HEAD" != ff7bb2589018cc079e375d65d5d44e89dc19fffc ] || [ -n "$(git -C "$REPO" status --porcelain)" ]; then
  echo 'R212-ABORT source or wheel mismatch'
  exit 5
fi
for path in "$PY" "$PROFILER" "$PROBE" "$PROMPT" "$MODEL"; do
  if [ ! -e "$path" ]; then
    echo "R212-ABORT missing=$path"
    exit 6
  fi
done
printf 'start_iso=%s\nstart_epoch=%s\nwheel_md5=%s\nprofiler_md5=%s\nsource_head=%s\nbuild=NOT_RUN\ndecode=FROZEN\n' "$START_ISO" "$START_EPOCH" "$WHEEL_MD5" "$PROFILER_MD5" "$ACTUAL_HEAD" > "$ROOT/results/preflight.env"
run_arm() {
  name=$1
  remaining=$((CAP_S - ($(date +%s) - START_EPOCH)))
  if [ "$remaining" -le 0 ]; then
    FAILED=1
    echo "R212-ARM-DONE arm=$name rc=124 cap_stop=true"
    return 124
  fi
  trace="$ROOT/traces/$name"
  raw="$ROOT/raw/$name"
  mkdir -p "$trace" "$raw"
  cmd=("$PROFILER" --kernel-trace true --output-format csv --output-directory "$trace" -- "$PY" "$PROBE" phi4-mini "$MODEL" "$raw" unprofiled)
  printf 'arm=%s command=' "$name" >> "$ROOT/command.txt"
  printf '%q ' "${cmd[@]}" >> "$ROOT/command.txt"
  printf '\n' >> "$ROOT/command.txt"
  echo "R212-ARM-START arm=$name iso=$(date -u +%Y-%m-%dT%H:%M:%SZ) timeout_s=$remaining reps=10 cold_excluded=1"
  (cd "$REPO" && env PYTHONPATH="$TARGET:$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$WHEEL_MD5" R70_BINARY_SOURCE="R212_${name}" R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=0 R141_PROMPT_JSON="$PROMPT" MLX_ROCM_QMM_PATH_TRACE=1 MLX_ROCM_RETILE_ATTENTION=0 FA_PROFILE=1 timeout "$remaining" "${cmd[@]}") > "$ROOT/logs/$name.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" > "$ROOT/results/$name.rc"
  if [ -f "$raw/phi4-mini-unprofiled.json" ]; then
    cp "$raw/phi4-mini-unprofiled.json" "$ROOT/results/$name.json"
  fi
  RUNS=$((RUNS + 1))
  if [ "$rc" -ne 0 ]; then FAILED=1; fi
  echo "R212-ARM-DONE arm=$name iso=$(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$rc"
  return "$rc"
}
run_arm shipped1 || FAILED=1
run_arm shipped2 || FAILED=1
DONE_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
DONE_EPOCH=$(date +%s)
ELAPSED=$((DONE_EPOCH - START_EPOCH))
printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\nelapsed_s=%s\nrc=%s\nfailed=%s\nruns_completed=%s/2\nwheel_md5=%s\nprofiler_md5=%s\nsource_head=%s\nbuild=NOT_RUN\ndecode=FROZEN\ngpu_used=true\n' "$START_ISO" "$START_EPOCH" "$DONE_ISO" "$DONE_EPOCH" "$ELAPSED" "$FAILED" "$FAILED" "$RUNS" "$WHEEL_MD5" "$PROFILER_MD5" "$ACTUAL_HEAD" > "$ROOT/session.env"
echo "R212-SESSION-DONE elapsed_s=$ELAPSED rc=$FAILED runs=$RUNS/2"
exit "$FAILED"
