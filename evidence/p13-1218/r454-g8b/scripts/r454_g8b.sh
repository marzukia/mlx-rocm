#!/bin/bash
set -u
OUT=${R454_G8B_OUT:-/var/tmp/r454-g8b-output}
WORK=${R454_G8B_WORK:-/var/tmp/r454-g8b-work}
TOOLS=${R454_G8B_TOOLS:-/var/tmp/r454-g8b-tools}
PROBE=$TOOLS/r454_g8b_probe.py
FINALIZE=$TOOLS/r454_g8b_finalize.py
ANALYZE=$TOOLS/r454_g8b_analyze.py
PINS=$TOOLS/expected_pins.json
PY=$HOME/.venvs/mlx-rocm-p13/bin/python
SITE=$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
REPO=/var/tmp/r446-main
DEP=/var/tmp/r446-python
HEAD=5708a0027ab31b2afe987d608d0153f8447451f5
WHEEL=7561f76800808802b65e8e639e4d7b42
HARNESS=d671a0cee1edbd6e3c4f79e594760ac2
ENGINE=d1a645aba96488dc8d6a3e27fb393397
QMM=86c83c51074720d41b086d3c4b5b257d
PHI4=$HOME/models/Phi-4-mini-instruct-q8full
MISTRAL=$HOME/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo 'R454-G8B-ABORT output exists'; exit 2; fi
if [ -e "$WORK" ] && [ -n "$(ls -A "$WORK" 2>/dev/null)" ]; then echo 'R454-G8B-ABORT work exists'; exit 2; fi
mkdir -p "$OUT" "$WORK"
exec 9>>/var/tmp/gpu.lock.1
if ! flock -n 9; then echo 'R454-G8B-ABORT gpu lock held'; exit 4; fi
printf '%s\n' 'r454-g8b-ruling-4520' >&9
ulimit -c 0
export HOME TMPDIR=/var/tmp XDG_CACHE_HOME=/var/tmp/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
export MLX_ROCM_PREFILL_CACHE_RELEASE=0 MLX_GDN_FUSE_MODEL=1 MLX_ROCM_F32_LOGITS=1 MLX_ROCM_LAST_POS_DEBUG=1
export MLX_ROCM_GEMM_F32_SOLUTION_INDEX=0 MLX_ROCM_GEMM_F32_BATCHED_SOLUTION_INDEX=0
export MLX_ROCM_PACKED_WORD_OUTPUT=0 R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$WHEEL"
export R70_OUTPUT_GATE=1 R70_REQUIRE_RESIDENCY=0 R446_DECODE=1 R454_DIRECT_DECODE=1 R454_G8B=1 R454_BUILD_FINGERPRINT="$WHEEL"
export PYTHONPATH="$REPO/python:$DEP:$SITE"
unset MLX_ROCM_LAST_POS_LOGITS MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES MLX_ROCM_QMM_DEQUANT_CACHE_SIZE MLX_QMV_NO_WIDE MLX_ROCM_QMM_PATH_TRACE MLX_ROCM_DEQUANT_F32_PIN
actual_head=$(git -C "$REPO" rev-parse HEAD)
actual_wheel=$(md5sum "$REPO/python/mlx/lib/libmlx.so" | cut -d' ' -f1)
actual_harness=$(md5sum "$REPO/harness/f32_logits.py" | cut -d' ' -f1)
actual_engine=$(md5sum "$REPO/mlx/backend/rocm/gemms/hipblaslt_gemm.cpp" | cut -d' ' -f1)
actual_qmm=$(md5sum "$REPO/mlx/backend/rocm/quantized/qmm.hip" | cut -d' ' -f1)
printf 'R454_G8B_PREFLIGHT repo=%s head=%s wheel=%s harness=%s engine=%s qmm=%s packed_word_output=0\n' "$REPO" "$actual_head" "$actual_wheel" "$actual_harness" "$actual_engine" "$actual_qmm"
if [ "$actual_head" != "$HEAD" ] || [ "$actual_wheel" != "$WHEEL" ] || [ "$actual_harness" != "$HARNESS" ] || [ "$actual_engine" != "$ENGINE" ] || [ "$actual_qmm" != "$QMM" ]; then
  printf 'R454_G8B_ABORT_WHEEL_MISMATCH expected_head=%s expected_wheel=%s expected_harness=%s expected_engine=%s expected_qmm=%s\n' "$HEAD" "$WHEEL" "$HARNESS" "$ENGINE" "$QMM"
  exit 5
fi
: >"$OUT/session.log"
START_EPOCH=$(date +%s)
SESSION_BOUND=${R454_G8B_BOUND:-900}
printf 'R454_G8B_START iso=%s head=%s wheel=%s harness=%s engine=%s qmm=%s probe_md5=%s finalizer_md5=%s analyzer_md5=%s processes=36 os_processes=12 arms=SUB,DB,M1 faces=phi4-mini,mistral-7b windows=128,256,512 processes_per_cell=2 reps_per_process=2 cold_policy=rep0_retained_and_excluded recipe=rocblas_f32_solution_index_0 packed_word_output=0 session_bound=%s expected_result_files=36\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$actual_head" "$actual_wheel" "$actual_harness" "$actual_engine" "$actual_qmm" "$(md5sum "$PROBE" | cut -d' ' -f1)" "$(md5sum "$FINALIZE" | cut -d' ' -f1)" "$(md5sum "$ANALYZE" | cut -d' ' -f1)" "$SESSION_BOUND" | tee -a "$OUT/session.log"
run_rc=0
run_cell() {
  face=$1; model=$2; window=$3; rep=$4
  dir="$WORK/$face-window$window-rep$rep"
  mkdir -p "$dir"
  now=$(date +%s); elapsed=$((now-START_EPOCH)); remaining=$((SESSION_BOUND-elapsed))
  if [ "$remaining" -lt 1 ]; then printf 'R454_G8B_ABORT session_bound elapsed_s=%s\n' "$elapsed" | tee -a "$OUT/session.log"; run_rc=1; return 1; fi
  bound=90; if [ "$remaining" -lt "$bound" ]; then bound=$remaining; fi
  export R70_REPS=2 R70_GEN_TOKENS="$window" R70_BINARY_SOURCE="R454_G8B_${face}_${window}_rep${rep}" R70_ENGINE_CHANGE=R454_G8B_SAME_CONTEXT_CONTROL
  printf 'R454_G8B_PROCESS_START run=%s face=%s window=%s rep=%s generation_tokens=%s bound_s=%s recipe=rocblas_f32_solution_index_0\n' "$face-window$window-rep$rep" "$face" "$window" "$rep" "$window" "$bound" | tee -a "$OUT/session.log"
  timeout "$bound" "$PY" "$PROBE" "$face" "$model" "$dir" unprofiled >"$dir/log" 2>&1
  rc=$?
  json="$dir/$face-unprofiled.json"
  if [ -f "$json" ]; then
    python3 "$FINALIZE" "$json" "$dir/log" "$OUT/session.log" "$OUT" "$face" "$window" "$rep" "$PINS" >>"$OUT/session.log" 2>&1
    finalize_rc=$?
    if [ "$finalize_rc" -ne 0 ]; then rc=$finalize_rc; fi
  else
    rc=1
  fi
  files=0
  for arm in SUB DB M1; do
    if [ -f "$OUT/$face/window$window/$arm/rep$rep/$face-unprofiled.json" ]; then files=$((files+1)); fi
  done
  printf 'R454_G8B_PROCESS_DONE run=%s rc=%s arm_result_files=%s wheel=%s\n' "$face-window$window-rep$rep" "$rc" "$files" "$actual_wheel" | tee -a "$OUT/session.log"
  if [ "$rc" -ne 0 ] || [ "$files" -ne 3 ]; then run_rc=1; return 1; fi
  return 0
}
stop=0
while IFS='|' read -r face model; do
  for window in 128 256 512; do
    for rep in 0 1; do
      run_cell "$face" "$model" "$window" "$rep" || { stop=1; break; }
    done
    if [ "$stop" -ne 0 ]; then break; fi
  done
  if [ "$stop" -ne 0 ]; then break; fi
done <<SPECS
phi4-mini|$PHI4
mistral-7b|$MISTRAL
SPECS
result_files=$(find "$OUT" -type f -name '*.json' | wc -l)
analysis_rc=1
if [ "$run_rc" -eq 0 ] && [ "$result_files" -eq 36 ]; then
  R454_G8B_ROOT="$OUT" R454_G8B_RAW="$OUT" R454_G8B_SESSION_LOG="$OUT/session.log" python3 "$ANALYZE" >>"$OUT/session.log" 2>&1
  analysis_rc=$?
fi
elapsed=$(( $(date +%s)-START_EPOCH ))
printf 'R454_G8B_DONE iso=%s elapsed_s=%s rc=%s result_files=%s expected_result_files=36 analysis_rc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$elapsed" "$run_rc" "$result_files" "$analysis_rc" | tee -a "$OUT/session.log"
if [ "$run_rc" -ne 0 ] || [ "$result_files" -ne 36 ] || [ "$analysis_rc" -ne 0 ]; then exit 1; fi
exit 0
