#!/bin/bash
set -u
OUT=${R454_G8_OUT:-/var/tmp/r454-g8-output}
TOOLS=${R454_G8_TOOLS:-/var/tmp/r454-tools}
PROBE=$TOOLS/r454_g8_probe.py
FINALIZE=$TOOLS/r454_g8_finalize.py
ANALYZE=$TOOLS/r454_g8_analyze.py
PINS=$TOOLS/expected_pins.json
PY=$HOME/.venvs/mlx-rocm-p13/bin/python
SITE=$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
REPO=/var/tmp/r454-g5b-tree
DEP=/var/tmp/r446-python
HEAD=069c73830fd4f0934d30cd62e6b04948c85556e4
WHEEL=ef04c7be047fa4be0ae8148d7ec4338d
HARNESS=80cda9160219d6d3a02b53aad8b9b230
ENGINE=2df8f7f97ed327ecf3f67de0f9570822
QMM=092dd6e06cfda540ad2d577a0c2104d0
PHI4=$HOME/models/Phi-4-mini-instruct-q8full
MISTRAL=$HOME/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo 'R454-G8-ABORT output exists'; exit 2; fi
mkdir -p "$OUT"
exec 9>>/var/tmp/gpu.lock.1
if ! flock -n 9; then echo 'R454-G8-ABORT gpu lock held'; exit 4; fi
printf '%s\n' 'r454-g8-ruling-4519' >&9
ulimit -c 0
export HOME TMPDIR=/var/tmp XDG_CACHE_HOME=/var/tmp/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
export MLX_ROCM_PREFILL_CACHE_RELEASE=0 MLX_GDN_FUSE_MODEL=1 MLX_ROCM_F32_LOGITS=1 MLX_ROCM_LAST_POS_DEBUG=1
export MLX_ROCM_GEMM_F32_SOLUTION_INDEX=0 MLX_ROCM_GEMM_F32_BATCHED_SOLUTION_INDEX=0
export MLX_ROCM_PACKED_WORD_OUTPUT=1 R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$WHEEL"
export R70_OUTPUT_GATE=1 R70_REQUIRE_RESIDENCY=0 R446_DECODE=1 R454_DIRECT_DECODE=1 R454_BUILD_FINGERPRINT="$WHEEL"
export PYTHONPATH="$REPO/python:$DEP:$SITE"
unset MLX_ROCM_LAST_POS_LOGITS MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES MLX_ROCM_QMM_DEQUANT_CACHE_SIZE MLX_QMV_NO_WIDE MLX_ROCM_QMM_PATH_TRACE MLX_ROCM_DEQUANT_F32_PIN
actual_head=$(git -C "$REPO" rev-parse HEAD)
actual_wheel=$(md5sum "$REPO/python/mlx/lib/libmlx.so" | cut -d' ' -f1)
actual_harness=$(md5sum "$REPO/harness/f32_logits.py" | cut -d' ' -f1)
actual_engine=$(md5sum "$REPO/mlx/backend/rocm/gemms/hipblaslt_gemm.cpp" | cut -d' ' -f1)
actual_qmm=$(md5sum "$REPO/mlx/backend/rocm/quantized/qmm.hip" | cut -d' ' -f1)
if [ "$actual_head" != "$HEAD" ] || [ "$actual_wheel" != "$WHEEL" ] || [ "$actual_harness" != "$HARNESS" ] || [ "$actual_engine" != "$ENGINE" ] || [ "$actual_qmm" != "$QMM" ]; then printf 'R454_G8_ABORT head=%s wheel=%s harness=%s engine=%s qmm=%s\n' "$actual_head" "$actual_wheel" "$actual_harness" "$actual_engine" "$actual_qmm"; exit 5; fi
: >"$OUT/session.log"
START_EPOCH=$(date +%s)
SESSION_BOUND=${R454_G8_BOUND:-360}
printf 'R454_G8_START iso=%s head=%s wheel=%s harness=%s engine=%s qmm=%s probe_md5=%s finalizer_md5=%s analyzer_md5=%s processes=12 faces=phi4-mini,mistral-7b windows=128,256,512 processes_per_cell=2 reps_per_process=2 cold_policy=rep0_retained_and_excluded recipe=rocblas_f32_solution_index_0 session_bound=%s expected_result_files=12\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$actual_head" "$actual_wheel" "$actual_harness" "$actual_engine" "$actual_qmm" "$(md5sum "$PROBE" | cut -d' ' -f1)" "$(md5sum "$FINALIZE" | cut -d' ' -f1)" "$(md5sum "$ANALYZE" | cut -d' ' -f1)" "$SESSION_BOUND" | tee -a "$OUT/session.log"
run_rc=0
run_cell() {
  face=$1; model=$2; window=$3; rep=$4
  dir="$OUT/$face/window$window/rep$rep"
  mkdir -p "$dir"
  now=$(date +%s); elapsed=$((now-START_EPOCH)); remaining=$((SESSION_BOUND-elapsed))
  if [ "$remaining" -lt 1 ]; then printf 'R454_G8_ABORT session_bound elapsed_s=%s\n' "$elapsed" | tee -a "$OUT/session.log"; run_rc=1; return 1; fi
  bound=60; if [ "$remaining" -lt "$bound" ]; then bound=$remaining; fi
  export R70_REPS=2 R70_GEN_TOKENS="$window" R70_BINARY_SOURCE="R454_G8_${face}_${window}_rep${rep}" R70_ENGINE_CHANGE=R454_G8_RECIPE_PIN_0
  printf 'R454_G8_PROCESS_START run=%s face=%s window=%s rep=%s generation_tokens=%s bound_s=%s recipe=rocblas_f32_solution_index_0\n' "$face-window$window-rep$rep" "$face" "$window" "$rep" "$window" "$bound" | tee -a "$OUT/session.log"
  timeout "$bound" "$PY" "$PROBE" "$face" "$model" "$dir" unprofiled >"$dir/log" 2>&1
  rc=$?
  json="$dir/$face-unprofiled.json"
  if [ -f "$json" ]; then
    python3 "$FINALIZE" "$json" "$dir/log" "$OUT/session.log" "$face" "$window" "$rep" "$PINS" >>"$OUT/session.log" 2>&1
    finalize_rc=$?
    if [ "$finalize_rc" -ne 0 ]; then rc=$finalize_rc; fi
    python3 - "$json" >>"$OUT/session.log" 2>&1 <<'PY'
import json,sys
p=json.load(open(sys.argv[1]))
print('R454_G8_VALID run=%s valid=%s gate8_valid=%s' % (p.get('run_id'),p.get('valid'),p.get('gate8_valid')))
sys.exit(0 if p.get('gate8_valid') else 2)
PY
    if [ "$?" -ne 0 ]; then rc=2; fi
  else
    rc=1
  fi
  files=$(find "$dir" -maxdepth 1 -type f -name '*.json' | wc -l)
  printf 'R454_G8_PROCESS_DONE run=%s rc=%s result_files=%s wheel=%s\n' "$face-window$window-rep$rep" "$rc" "$files" "$actual_wheel" | tee -a "$OUT/session.log"
  if [ "$rc" -ne 0 ] || [ "$files" -ne 1 ]; then run_rc=1; return 1; fi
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
if [ "$run_rc" -eq 0 ] && [ "$result_files" -eq 12 ]; then
  R454_G8_ROOT="$OUT" R454_G8_RAW="$OUT" R454_G8_SESSION_LOG="$OUT/session.log" python3 "$ANALYZE" >>"$OUT/session.log" 2>&1
  analysis_rc=$?
fi
elapsed=$(( $(date +%s)-START_EPOCH ))
printf 'R454_G8_DONE iso=%s elapsed_s=%s rc=%s result_files=%s expected_result_files=12 analysis_rc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$elapsed" "$run_rc" "$result_files" "$analysis_rc" | tee -a "$OUT/session.log"
if [ "$run_rc" -ne 0 ] || [ "$result_files" -ne 12 ] || [ "$analysis_rc" -ne 0 ]; then exit 1; fi
exit 0
