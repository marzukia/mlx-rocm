#!/bin/bash
set -u
ROOT=${R162_ROOT:?}
REPO=${R162_REPO:?}
VENV=${R162_VENV:?}
DEPS=${R162_DEPS:?}
PROFILER=${R162_PROFILER:?}
PROBE=${R162_PROBE:?}
MODEL=${R162_MODEL:?}
PROMPT=${R162_PROMPT:?}
MD5=${R162_EXPECTED_MD5:?}
HEAD=${R162_EXPECTED_HEAD:?}
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
unset PYTHONPATH MLX_SDPA_NO_WMMA FA_PROFILE R140_PROMPT_JSON R141_PROMPT_JSON MLX_ROCM_R159 MLX_ROCM_RETILE_ATTENTION
ulimit -c 0
if [ -d "$ROOT" ] && [ -n "$(find "$ROOT" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
  printf 'R162-ABORT output_dir_nonempty dir=%s\n' "$ROOT"
  exit 2
fi
mkdir -p "$ROOT/raw" "$ROOT/logs" "$ROOT/results" "$ROOT/traces"
PYROOT=$VENV/lib/python3.14/site-packages
PY=$VENV/bin/python
for path in "$PY" "$PROBE" "$PROFILER" "$PYROOT/mlx/lib/libmlx.so" "$MODEL" "$PROMPT"; do
  [ -e "$path" ] || { printf 'R162-ABORT missing=%s\n' "$path"; exit 1; }
done
[ "$(md5sum "$PYROOT/mlx/lib/libmlx.so" | cut -d' ' -f1)" = "$MD5" ] || { printf 'R162-ABORT wheel_mismatch\n'; exit 1; }
[ "$(git -C "$REPO" rev-parse HEAD)" = "$HEAD" ] || { printf 'R162-ABORT repo_head_mismatch\n'; exit 1; }
[ -z "$(git -C "$REPO" status --porcelain)" ] || { printf 'R162-ABORT repo_not_clean\n'; exit 1; }
exec 9>>$HOME/gpu.lock.1
if ! flock -n 9; then printf 'R162-ABORT gpu_lock_held\n'; exit 4; fi
printf '%s\n' 'r162-resource' >&9
START_EPOCH=$(date +%s)
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
FAILED=0
finish() {
  rc=$?
  [ "$rc" -eq 0 ] || FAILED=1
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  done_epoch=$(date +%s)
  {
    printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\n' "$START_ISO" "$START_EPOCH" "$done_iso" "$done_epoch"
    printf 'elapsed_s=%s\nfailed=%s\nrc=%s\nwheel_md5=%s\nsource_head=%s\nbuild=false\ngpu_used=true\n' "$((done_epoch-START_EPOCH))" "$FAILED" "$rc" "$MD5" "$HEAD"
  } >"$ROOT/session.env"
  printf 'R162-RESOURCE-DONE iso=%s elapsed_s=%s rc=%s\n' "$done_iso" "$((done_epoch-START_EPOCH))" "$rc"
}
trap finish EXIT
printf 'R162-OUTPUT dir=%s\n' "$ROOT"
printf 'R162-PROFILER path=%s md5=%s\n' "$PROFILER" "$(md5sum "$PROFILER" | cut -d' ' -f1)"
printf 'R162-START iso=%s wheel_md5=%s head=%s resource_only=1\n' "$START_ISO" "$MD5" "$HEAD"
run_arm() {
  arm=$1
  flag=$2
  out="$ROOT/raw/$arm"
  trace="$ROOT/traces/$arm"
  logfile="$ROOT/logs/$arm.log"
  if [ -d "$out" ] && [ -n "$(find "$out" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
    printf 'R162-ABORT arm_output_nonempty arm=%s dir=%s\n' "$arm" "$out"
    return 2
  fi
  if [ -d "$trace" ] && [ -n "$(find "$trace" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
    printf 'R162-ABORT arm_trace_nonempty arm=%s dir=%s\n' "$arm" "$trace"
    return 2
  fi
  mkdir -p "$out" "$trace"
  printf 'R162-ARM-START arm=%s flag=%s output=%s\n' "$arm" "$flag" "$out"
  (
    cd "$REPO" || exit 1
    env MLX_ROCM_RETILE_ATTENTION=0 MLX_ROCM_R159="$flag" PYTHONPATH="$PYROOT:$DEPS" R89_PYROOT="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE="R162_resource_$arm" R70_REQUIRE_RESIDENCY=1 R70_REPS=1 R70_OUTPUT_GATE=0 MLX_ROCM_QMM_PATH_TRACE=1 R140_PROMPT_JSON="$PROMPT" R141_PROMPT_JSON="$PROMPT" \
      timeout 60 "$PROFILER" --kernel-trace -d "$trace" -f csv -- "$PY" "$PROBE" phi4-mini "$MODEL" "$out" unprofiled
  ) >"$logfile" 2>&1
  rc=$?
  printf '%s\n' "$rc" >"$ROOT/results/$arm.rc"
  if [ -f "$out/phi4-mini-unprofiled.json" ]; then cp "$out/phi4-mini-unprofiled.json" "$ROOT/results/$arm.json"; fi
  printf 'R162-ARM-DONE arm=%s rc=%s\n' "$arm" "$rc"
  [ "$rc" -eq 0 ] || FAILED=1
  return "$rc"
}
run_arm control 0 || true
run_arm candidate 1 || true
exit "$FAILED"
