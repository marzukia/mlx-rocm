#!/bin/bash
set -u
OUT=${R454_G6CR_OUT:-/var/tmp/r454-g6cr-output}
TOOLS=${R454_G6CR_TOOLS:-/var/tmp/r454-tools}
PROBE=$TOOLS/r454_g6cr_probe.py
FINALIZE=$TOOLS/r454_g6cr_finalize.py
PINS=$TOOLS/expected_pins.json
PY=$HOME/.venvs/mlx-rocm-p13/bin/python
SITE=$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
REPO=${R454_G6CR_REPO:-/var/tmp/r454-g5b-tree}
DEP=${R454_G6CR_DEP:-/var/tmp/r446-python}
HEAD=069c73830fd4f0934d30cd62e6b04948c85556e4
WHEEL=ef04c7be047fa4be0ae8148d7ec4338d
HARNESS=80cda9160219d6d3a02b53aad8b9b230
ENGINE=2df8f7f97ed327ecf3f67de0f9570822
QMM=092dd6e06cfda540ad2d577a0c2104d0
GEMMA=$HOME/models/gemma-4-e4b-it-4bit
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo 'R454-G6C-ABORT output exists'; exit 2; fi
mkdir -p "$OUT"
exec 9>>/var/tmp/gpu.lock.1
if ! flock -n 9; then echo 'R454-G6C-ABORT gpu lock held'; exit 4; fi
printf '%s\n' 'r454-g6cr-ruling-4516' >&9
ulimit -c 0
export HOME TMPDIR=/var/tmp XDG_CACHE_HOME=/var/tmp/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
export MLX_ROCM_PREFILL_CACHE_RELEASE=0 MLX_GDN_FUSE_MODEL=1 MLX_ROCM_F32_LOGITS=1 MLX_ROCM_LAST_POS_DEBUG=1
export MLX_ROCM_GEMM_F32_SOLUTION_INDEX=0 MLX_ROCM_GEMM_F32_BATCHED_SOLUTION_INDEX=0
export R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$WHEEL" R70_REPS=2 R70_GEN_TOKENS=8 R70_OUTPUT_GATE=1 R70_REQUIRE_RESIDENCY=0 R446_DECODE=0 R454_BUILD_FINGERPRINT="$WHEEL"
export PYTHONPATH="$REPO/python:$DEP:$SITE"
unset MLX_ROCM_LAST_POS_LOGITS MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES MLX_ROCM_QMM_DEQUANT_CACHE_SIZE MLX_QMV_NO_WIDE MLX_ROCM_QMM_PATH_TRACE
actual_head=$(git -C "$REPO" rev-parse HEAD)
actual_wheel=$(md5sum "$REPO/python/mlx/lib/libmlx.so" | cut -d' ' -f1)
actual_harness=$(md5sum "$REPO/harness/f32_logits.py" | cut -d' ' -f1)
actual_engine=$(md5sum "$REPO/mlx/backend/rocm/gemms/hipblaslt_gemm.cpp" | cut -d' ' -f1)
actual_qmm=$(md5sum "$REPO/mlx/backend/rocm/quantized/qmm.hip" | cut -d' ' -f1)
if [ "$actual_head" != "$HEAD" ] || [ "$actual_wheel" != "$WHEEL" ] || [ "$actual_harness" != "$HARNESS" ] || [ "$actual_engine" != "$ENGINE" ] || [ "$actual_qmm" != "$QMM" ]; then printf 'R454_G6CR_ABORT head=%s wheel=%s harness=%s engine=%s qmm=%s\n' "$actual_head" "$actual_wheel" "$actual_harness" "$actual_engine" "$actual_qmm"; exit 5; fi
: >"$OUT/session.log"
START_EPOCH=$(date +%s)
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
printf 'R454_G6CR_START iso=%s head=%s wheel=%s harness=%s engine=%s qmm=%s probe_md5=%s processes=10 face=gemma-4-e4b arms=hybrid,full-off processes_per_arm=5 reps_per_process=2 generation_tokens=8 target_leg=prefill recipe=rocblas_f32_solution_index_0 single_index=0 batched_index=0 cold_policy=rep0_retained_and_excluded session_bound=120 expected_result_files=10\n' "$START_ISO" "$actual_head" "$actual_wheel" "$actual_harness" "$actual_engine" "$actual_qmm" "$(md5sum "$PROBE" | cut -d' ' -f1)" | tee -a "$OUT/session.log"
run_rc=0
run_arm() {
  arm=$1; rep=$2
  dir="$OUT/gemma-4-e4b/$arm/rep$rep"
  mkdir -p "$dir"
  now=$(date +%s); elapsed=$((now-START_EPOCH)); remaining=$((120-elapsed))
  if [ "$remaining" -lt 1 ]; then printf 'R454_G6CR_ABORT session_bound elapsed_s=%s\n' "$elapsed" | tee -a "$OUT/session.log"; run_rc=1; return 1; fi
  bound=45; if [ "$remaining" -lt "$bound" ]; then bound=$remaining; fi
  export R454_G6CR_RUN_ID="gemma-4-e4b-$arm-rep$rep" R70_BINARY_SOURCE="R454_G6CR_${arm}_rep${rep}" R70_ENGINE_CHANGE="R454_G6CR_RECIPE_PIN_0" MLX_ROCM_PACKED_WORD_OUTPUT=0
  printf 'R454_G6CR_ARM_START run=%s arm=%s rep=%s packed_prefill=0 packed_decode=%s recipe=rocblas_f32_solution_index_0 bound_s=%s\n' "$arm-rep$rep" "$arm" "$rep" "$([ "$arm" = full-off ] && echo 0 || echo 1)" "$bound" | tee -a "$OUT/session.log"
  timeout "$bound" "$PY" "$PROBE" gemma-4-e4b "$GEMMA" "$dir" "$arm" >"$dir/log" 2>&1
  rc=$?
  json="$dir/gemma-4-e4b-$arm.json"
  if [ -f "$json" ]; then
    python3 "$FINALIZE" "$json" "$dir/log" "$OUT/session.log" >>"$OUT/session.log" 2>&1
    python3 - "$json" "$PINS" >>"$OUT/session.log" 2>&1 <<'PY'
import json,sys
result_path,pins_path=sys.argv[1:]
d=json.load(open(result_path)); p=json.load(open(pins_path))['gemma-4-e4b']['pr']; out=d.get('output_gate',{})
checks={'stream_8':out.get('stream_sha')==p['stream_8'],'tokens_8':out.get('generated_token_ids')==p['tokens_8'],'logits_8':out.get('logits_sha256')==p['logits_sha256']}
print('R454_G6CR_COMPARE run=%s checks=%s actual_stream=%s expected_stream=%s actual_logits=%s expected_logits=%s' % (d.get('run_id'),checks,out.get('stream_sha'),p['stream_8'],out.get('logits_sha256'),p['logits_sha256']))
sys.exit(0 if checks['stream_8'] and checks['tokens_8'] else 2)
PY
    if [ "$?" -ne 0 ]; then rc=2; fi
  else
    rc=1
  fi
  files=$(find "$dir" -maxdepth 1 -type f -name '*.json' | wc -l)
  printf 'R454_G6CR_ARM_DONE run=%s rc=%s result_files=%s wheel=%s\n' "$arm-rep$rep" "$rc" "$files" "$WHEEL" | tee -a "$OUT/session.log"
  if [ "$rc" -ne 0 ] || [ "$files" -ne 1 ]; then run_rc=1; return 1; fi
  return 0
}
for rep in 0 1 2 3 4; do
  if [ "$rep" -eq 0 ] || [ "$rep" -eq 2 ] || [ "$rep" -eq 4 ]; then arms='hybrid full-off'; else arms='full-off hybrid'; fi
  for arm in $arms; do run_arm "$arm" "$rep" || run_rc=1; done
done
elapsed=$(( $(date +%s)-START_EPOCH ))
result_files=$(find "$OUT" -type f -name '*.json' | wc -l)
printf 'R454_G6CR_DONE iso=%s elapsed_s=%s rc=%s result_files=%s expected_result_files=10\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$elapsed" "$run_rc" "$result_files" | tee -a "$OUT/session.log"
if [ "$run_rc" -ne 0 ] || [ "$result_files" -ne 10 ]; then exit 1; fi
exit 0
