#!/bin/bash
set -u
ROOT=${R6_ROOT:?}
REPO=${R6_REPO:?}
VENV=${R6_VENV:?}
DEPS=${R6_DEPS:?}
PROBE=${R6_PROBE:?}
PROFILER=${R6_PROFILER:?}
GATE=${R6_GATE:?}
AUDIT=${R6_AUDIT:?}
MD5=${R6_MD5:?}
HEAD=${R6_HEAD:?}
MODEL=${R6_MODEL:?}
PROMPT=${R6_PROMPT:?}
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
unset PYTHONPATH MLX_SDPA_NO_WMMA FA_PROFILE R140_PROMPT_JSON R141_PROMPT_JSON MLX_ROCM_R159 MLX_ROCM_RETILE_ATTENTION MLX_ROCM_QMM_FUSED_UNPACK MLX_ROCM_QMM_ROW_REUSE MLX_ROCM_WMMA_QMM
ulimit -c 0
if [ -e "$ROOT" ] && [ -n "$(find "$ROOT" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
  printf 'R6-ABORT output_dir_nonempty dir=%s\n' "$ROOT"
  exit 2
fi
mkdir -p "$ROOT/logs" "$ROOT/results" "$ROOT/traces/arm"
PYROOT=$VENV/lib/python3.14/site-packages
PY=$VENV/bin/python
[ "$(md5sum "$PYROOT/mlx/lib/libmlx.so" | cut -d' ' -f1)" = "$MD5" ] || { printf 'R6-ABORT wheel_mismatch\n'; exit 1; }
[ "$(git -C "$REPO" rev-parse HEAD)" = "$HEAD" ] || { printf 'R6-ABORT repo_head_mismatch\n'; exit 1; }
[ -z "$(git -C "$REPO" status --porcelain)" ] || { printf 'R6-ABORT repo_not_clean\n'; exit 1; }
exec 9>>$HOME/gpu.lock.1
if ! flock -n 9; then printf 'R6-ABORT gpu_lock_held\n'; exit 4; fi
printf '%s\n' 'r6-steady-replay' >&9
START_EPOCH=$(date +%s)
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
FAILED=0
log() { printf '%s\n' "$*" | tee -a "$ROOT/session.log"; }
finish() {
  rc=$?
  flock -u 9 2>/dev/null || true
  [ "$rc" -eq 0 ] || FAILED=1
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  done_epoch=$(date +%s)
  {
    printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\n' "$START_ISO" "$START_EPOCH" "$done_iso" "$done_epoch"
    printf 'elapsed_s=%s\nfailed=%s\nrc=%s\nwheel_md5=%s\nsource_head=%s\nreps=6\nbuild=false\ngpu_used=true\n' "$((done_epoch-START_EPOCH))" "$FAILED" "$rc" "$MD5" "$HEAD"
  } >"$ROOT/session.env"
  log "R6-SESSION-DONE iso=$done_iso elapsed_s=$((done_epoch-START_EPOCH)) rc=$rc failed=$FAILED"
}
trap finish EXIT
log "R6-START iso=$START_ISO wheel_md5=$MD5 head=$HEAD reps=6 profiled=true build=false"
(
  cd "$REPO" || exit 1
  env -u MLX_ROCM_QMM_FUSED_UNPACK -u MLX_ROCM_QMM_ROW_REUSE -u MLX_ROCM_WMMA_QMM MLX_ROCM_RETILE_ATTENTION=0 MLX_ROCM_R159=1 PYTHONPATH="$PYROOT:$DEPS" R89_PYROOT="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE=R6_STEADY R70_REQUIRE_RESIDENCY=0 R70_REPS=6 R70_OUTPUT_GATE=0 MLX_ROCM_QMM_PATH_TRACE=1 R141_PROMPT_JSON="$PROMPT" bash -c 'env | sort'
) >"$ROOT/logs/arm.env"
trace="$ROOT/traces/arm"
(
  cd "$REPO" || exit 1
  timeout -k 5 180 "$PROFILER" --kernel-trace -d "$trace" -f csv -- env -u MLX_ROCM_QMM_FUSED_UNPACK -u MLX_ROCM_QMM_ROW_REUSE -u MLX_ROCM_WMMA_QMM MLX_ROCM_RETILE_ATTENTION=0 MLX_ROCM_R159=1 PYTHONPATH="$PYROOT:$DEPS" R89_PYROOT="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE=R6_STEADY R70_REQUIRE_RESIDENCY=0 R70_REPS=6 R70_OUTPUT_GATE=0 MLX_ROCM_QMM_PATH_TRACE=1 R141_PROMPT_JSON="$PROMPT" "$PY" "$PROBE" phi4-mini "$MODEL" "$ROOT/raw" unprofiled
) >"$ROOT/logs/arm.log" 2>&1
rc=$?
if [ -d "$REPO/.rocprofv3" ]; then mv "$REPO/.rocprofv3" "$ROOT/profiler-cache"; fi
printf '%s\n' "$rc" >"$ROOT/results/arm.rc"
rows=$(python3 -c 'import sys; from pathlib import Path; root=Path(sys.argv[1]); print(sum(max(0,sum(1 for _ in f.open(errors="replace"))-1) for f in root.rglob("*_kernel_trace.csv")))' "$trace")
log "R6-PROFILE-ROW-COUNT rows=$rows rc=$rc"
if [ "$rc" -ne 0 ] || [ "$rows" -eq 0 ]; then
  log "R6-PROFILE-ABORT reason=ZERO_TRACE_ROWS_OR_PROFILER_RC"
  exit 1
fi
python3 "$GATE" --arm-log "$ROOT/logs/arm.log" --require-route DEQUANT --output "$ROOT/route-log.json" >"$ROOT/logs/route-log.stdout" || exit 1
trace_file=$(find "$trace" -name '*kernel_trace.csv' -print -quit)
python3 "$GATE" --arm-log /dev/null --arm-trace "$trace_file" --require-route affine_dequantize_packed_kernel --output "$ROOT/route-trace.json" >"$ROOT/logs/route-trace.stdout" || exit 1
python3 "$AUDIT" --raw "$ROOT/raw/phi4-mini-unprofiled.json" --trace "$trace" --output "$ROOT/analysis.json" | tee "$ROOT/rollup.log"
log 'R6-SESSION-PASS'
