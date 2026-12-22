#!/bin/bash
set -u
ROOT=<HOME>/tmp-r29/r213-shipped
TMP_ROOT=<HOME>/tmp-r29
REPO=<HOME>/r72-pr-control-20261222
TARGET=<HOME>/r72-pr-target-20261221
PY=<HOME>/.venvs/mlx-rocm-p13/bin/python
PYROOT=<HOME>/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
PROFILER=/models/radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3
PROBE=/var/tmp/r211-lane/evidence/p13-1218/r150-attention/scripts/r70_probe.py
PROMPT=/var/tmp/r211-lane/evidence/p13-1218/r150-attention/phi4-prompt.json
MODEL=<HOME>/models/Phi-4-mini-instruct-q8full
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
START_EPOCH=$(date +%s)
FAILED=0
if [ -e "$ROOT/session.env" ]; then
  echo 'R213-ABORT prior session output present'
  exit 2
fi
mkdir -p "$ROOT/logs" "$ROOT/results" "$ROOT/raw" "$ROOT/traces" "$TMP_ROOT/cache"
exec 9>><HOME>/gpu.lock.1
if ! flock -n 9; then
  echo 'R213-ABORT gpu lock held'
  exit 4
fi
printf 'r213-root-filesystem-profiled-retry\n' >&9
ulimit -c 0
{
  echo "BEFORE_RUN_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  df -h "$TMP_ROOT" /tmp
  df -i "$TMP_ROOT" /tmp
  findmnt -T "$TMP_ROOT" -o TARGET,SOURCE,FSTYPE,OPTIONS
  ulimit -a
  if command -v quota >/dev/null 2>&1; then quota -s; else echo 'quota=UNAVAILABLE'; fi
  printf 'R213_WRITE_PROBE\n' > "$ROOT/write-probe"
  echo 'WRITE_PROBE=OK'
} | tee "$ROOT/preflight-quota.log"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
export HOME=<HOME> TMPDIR="$TMP_ROOT" XDG_CACHE_HOME="$TMP_ROOT/cache"
WHEEL_MD5=$(md5sum "$TARGET/mlx/lib/libmlx.so" | cut -d' ' -f1)
PROFILER_MD5=$(md5sum "$PROFILER" | cut -d' ' -f1)
ACTUAL_HEAD=$(git -C "$REPO" rev-parse HEAD)
if [ "$WHEEL_MD5" != 637ff91e27b1ed966bec41335bd6e674 ] || [ "$ACTUAL_HEAD" != ff7bb2589018cc079e375d65d5d44e89dc19fffc ] || [ -n "$(git -C "$REPO" status --porcelain)" ]; then
  echo 'R213-ABORT source or wheel mismatch'
  exit 5
fi
for path in "$PY" "$PROFILER" "$PROBE" "$PROMPT" "$MODEL"; do
  if [ ! -e "$path" ]; then
    echo "R213-ABORT missing=$path"
    exit 6
  fi
done
printf 'start_iso=%s\nstart_epoch=%s\nwheel_md5=%s\nprofiler_md5=%s\nsource_head=%s\ntmpdir=%s\noutput_root=%s\nbuild=NOT_RUN\ndecode=FROZEN\n' "$START_ISO" "$START_EPOCH" "$WHEEL_MD5" "$PROFILER_MD5" "$ACTUAL_HEAD" "$TMPDIR" "$ROOT" > "$ROOT/results/preflight.env"
name=shipped-retry
trace="$ROOT/traces/$name"
raw="$ROOT/raw/$name"
mkdir -p "$trace" "$raw"
cmd=("$PROFILER" --kernel-trace true --output-format csv --output-directory "$trace" -- "$PY" "$PROBE" phi4-mini "$MODEL" "$raw" unprofiled)
printf 'arm=%s tmpdir=%s command=' "$name" "$TMPDIR" >> "$ROOT/command.txt"
printf '%q ' "${cmd[@]}" >> "$ROOT/command.txt"
printf '\n' >> "$ROOT/command.txt"
echo "R213-ARM-START arm=$name iso=$(date -u +%Y-%m-%dT%H:%M:%SZ) timeout_s=60 reps=10 cold_excluded=1 tmpdir=$TMPDIR"
(cd "$REPO" && env PYTHONPATH="$TARGET:$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$WHEEL_MD5" R70_BINARY_SOURCE="R213_${name}" R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=0 R141_PROMPT_JSON="$PROMPT" MLX_ROCM_QMM_PATH_TRACE=1 MLX_ROCM_RETILE_ATTENTION=0 FA_PROFILE=1 timeout 60 "${cmd[@]}") > "$ROOT/logs/$name.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$ROOT/results/$name.rc"
if [ -f "$raw/phi4-mini-unprofiled.json" ]; then
  cp "$raw/phi4-mini-unprofiled.json" "$ROOT/results/$name.json"
fi
if [ "$rc" -ne 0 ]; then FAILED=1; fi
DONE_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
DONE_EPOCH=$(date +%s)
ELAPSED=$((DONE_EPOCH - START_EPOCH))
printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\nelapsed_s=%s\nrc=%s\nruns_completed=1/1\nwheel_md5=%s\nprofiler_md5=%s\nsource_head=%s\ntmpdir=%s\noutput_root=%s\nbuild=NOT_RUN\ndecode=FROZEN\ngpu_used=true\ncard_budget_s=10\n' "$START_ISO" "$START_EPOCH" "$DONE_ISO" "$DONE_EPOCH" "$ELAPSED" "$FAILED" "$WHEEL_MD5" "$PROFILER_MD5" "$ACTUAL_HEAD" "$TMPDIR" "$ROOT" > "$ROOT/session.env"
echo "R213-ARM-DONE arm=$name iso=$DONE_ISO rc=$rc elapsed_s=$ELAPSED"
echo "R213-SESSION-DONE elapsed_s=$ELAPSED rc=$FAILED runs=1/1"
exit "$FAILED"
