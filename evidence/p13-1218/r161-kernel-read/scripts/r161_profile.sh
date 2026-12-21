#!/bin/bash
set -u
ROOT=${R161_ROOT:?}
REPO=${R161_REPO:?}
VENV=${R161_VENV:?}
DEPS=${R161_DEPS:?}
PROFILER=${R161_PROFILER:?}
PROBE=${R161_PROBE:?}
MODEL=${R161_MODEL:?}
PROMPT=${R161_PROMPT:?}
MD5=e91103079fb250d037b8374f313ea9e0
HEAD=890a863b55f08405fe02c1dbb5d37ad337d7edf6
CAP_S=${R161_CAP_S:-90}
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
unset PYTHONPATH MLX_SDPA_NO_WMMA FA_PROFILE R140_PROMPT_JSON R141_PROMPT_JSON MLX_ROCM_R159 MLX_ROCM_RETILE_ATTENTION
ulimit -c 0
if [ -d "$ROOT" ] && [ -n "$(find "$ROOT" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
  printf 'R161-ABORT output_dir_nonempty dir=%s\n' "$ROOT"
  exit 2
fi
mkdir -p "$ROOT/raw" "$ROOT/trace" "$ROOT/results"
PYROOT=$VENV/lib/python3.14/site-packages
PY=$VENV/bin/python
for path in "$PY" "$PROBE" "$PROFILER" "$PYROOT/mlx/lib/libmlx.so" "$MODEL" "$PROMPT"; do
  [ -e "$path" ] || { printf 'R161-ABORT missing=%s\n' "$path"; exit 1; }
done
[ "$(md5sum "$PYROOT/mlx/lib/libmlx.so" | cut -d' ' -f1)" = "$MD5" ] || { printf 'R161-ABORT wheel_mismatch\n'; exit 1; }
[ "$(git -C "$REPO" rev-parse HEAD)" = "$HEAD" ] || { printf 'R161-ABORT repo_head_mismatch\n'; exit 1; }
[ -z "$(git -C "$REPO" status --porcelain)" ] || { printf 'R161-ABORT repo_not_clean\n'; exit 1; }
exec 9>>$HOME/gpu.lock.1
if ! flock -n 9; then printf 'R161-ABORT gpu_lock_held\n'; exit 4; fi
printf '%s\n' 'r161-shipped-profile' >&9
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
  printf 'R161-DONE iso=%s elapsed_s=%s rc=%s\n' "$done_iso" "$((done_epoch-START_EPOCH))" "$rc"
}
trap finish EXIT
printf 'R161-OUTPUT dir=%s\n' "$ROOT"
printf 'R161-PROFILER path=%s md5=%s\n' "$PROFILER" "$(md5sum "$PROFILER" | cut -d' ' -f1)"
printf 'R161-START iso=%s cap_s=%s wheel_md5=%s head=%s reps=10 cold_excluded=1\n' "$START_ISO" "$CAP_S" "$MD5" "$HEAD"
(
  cd "$REPO" || exit 1
  env MLX_ROCM_RETILE_ATTENTION=0 PYTHONPATH="$PYROOT:$DEPS" R89_PYROOT="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE="R161_shipped_profile" R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=1 MLX_ROCM_QMM_PATH_TRACE=1 R140_PROMPT_JSON="$PROMPT" R141_PROMPT_JSON="$PROMPT" \
    timeout "$CAP_S" "$PROFILER" --pmc OccupancyPercent MeanOccupancyPerCU --kernel-include-regex kernel_sdpa_flash_wmma --kernel-trace -d "$ROOT/trace" -f csv -- "$PY" "$PROBE" phi4-mini "$MODEL" "$ROOT/raw" unprofiled
) >"$ROOT/run.log" 2>&1
rc=$?
printf '%s\n' "$rc" >"$ROOT/results/run.rc"
if [ -f "$ROOT/raw/phi4-mini-unprofiled.json" ]; then cp "$ROOT/raw/phi4-mini-unprofiled.json" "$ROOT/results/run.json"; fi
find "$ROOT/trace" -type f -print0 | sort -z | xargs -0 -r md5sum >"$ROOT/results/trace-md5.txt"
exit "$rc"
