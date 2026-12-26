#!/bin/bash
set -u
OUT=${R454_G13_OUT:-/var/tmp/r454-g13-output}
TOOLS=${R454_G13_TOOLS:-/var/tmp/r454-g13-tools}
PROBE=$TOOLS/r454_g13_probe.py
G11_PROBE=$TOOLS/r454_g11_probe.py
FINALIZE=$TOOLS/r454_g13_finalize.py
PY=$HOME/.venvs/mlx-rocm-p13/bin/python
REPO=/var/tmp/r446-main
DEP=/var/tmp/r446-python
SITE=$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
HEAD=5708a0027ab31b2afe987d608d0153f8447451f5
WHEEL=7561f76800808802b65e8e639e4d7b42
HARNESS=d671a0cee1edbd6e3c4f79e594760ac2
ENGINE=d1a645aba96488dc8d6a3e27fb393397
QMM=86c83c51074720d41b086d3c4b5b257d
PROBE_MD5=0a1527fd605583759477e30992147ff4
G11_PROBE_MD5=6ecd3514d345cb2574e222e0d8b542fd
FINALIZE_MD5=c77631f4582d95d23cb798e78103e08f
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo 'GATE13-ABORT output exists'; exit 2; fi
mkdir -p "$OUT"
exec 9>>/var/tmp/gpu.lock.1
if ! flock -n 9; then echo 'GATE13-ABORT gpu lock held'; exit 4; fi
printf '%s\n' 'r454-gate13-fixed-probes' >&9
ulimit -c 0
export HOME TMPDIR=/var/tmp XDG_CACHE_HOME=/var/tmp/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
export MLX_ROCM_PREFILL_CACHE_RELEASE=0 MLX_GDN_FUSE_MODEL=1 MLX_ROCM_F32_LOGITS=1 MLX_ROCM_LAST_POS_DEBUG=1
export MLX_ROCM_GEMM_F32_SOLUTION_INDEX=0 MLX_ROCM_GEMM_F32_BATCHED_SOLUTION_INDEX=0
export MLX_ROCM_PACKED_WORD_OUTPUT=0 R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$WHEEL"
export R70_OUTPUT_GATE=0 R70_REQUIRE_RESIDENCY=0 R446_DECODE=1 R454_DIRECT_DECODE=1 R454_BUILD_FINGERPRINT="$WHEEL"
export PYTHONPATH="$REPO/python:$DEP:$SITE"
unset MLX_ROCM_LAST_POS_LOGITS MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES MLX_ROCM_QMM_DEQUANT_CACHE_SIZE MLX_QMV_NO_WIDE MLX_ROCM_QMM_PATH_TRACE MLX_ROCM_DEQUANT_F32_PIN R454_G8B
actual_head=$(git -C "$REPO" rev-parse HEAD)
actual_wheel=$(md5sum "$REPO/python/mlx/lib/libmlx.so" | cut -d' ' -f1)
actual_harness=$(md5sum "$REPO/harness/f32_logits.py" | cut -d' ' -f1)
actual_engine=$(md5sum "$REPO/mlx/backend/rocm/gemms/hipblaslt_gemm.cpp" | cut -d' ' -f1)
actual_qmm=$(md5sum "$REPO/mlx/backend/rocm/quantized/qmm.hip" | cut -d' ' -f1)
actual_probe=$(md5sum "$PROBE" | cut -d' ' -f1)
actual_g11=$(md5sum "$G11_PROBE" | cut -d' ' -f1)
actual_finalize=$(md5sum "$FINALIZE" | cut -d' ' -f1)
if [ "$actual_head" != "$HEAD" ] || [ "$actual_wheel" != "$WHEEL" ] || [ "$actual_harness" != "$HARNESS" ] || [ "$actual_engine" != "$ENGINE" ] || [ "$actual_qmm" != "$QMM" ] || [ "$actual_probe" != "$PROBE_MD5" ] || [ "$actual_g11" != "$G11_PROBE_MD5" ] || [ "$actual_finalize" != "$FINALIZE_MD5" ]; then
  printf 'GATE13_ABORT_WHEEL_MISMATCH expected_head=%s expected_wheel=%s expected_harness=%s expected_engine=%s expected_qmm=%s expected_probe=%s expected_g11_probe=%s expected_finalizer=%s actual_head=%s actual_wheel=%s actual_harness=%s actual_engine=%s actual_qmm=%s actual_probe=%s actual_g11_probe=%s actual_finalizer=%s\n' "$HEAD" "$WHEEL" "$HARNESS" "$ENGINE" "$QMM" "$PROBE_MD5" "$G11_PROBE_MD5" "$FINALIZE_MD5" "$actual_head" "$actual_wheel" "$actual_harness" "$actual_engine" "$actual_qmm" "$actual_probe" "$actual_g11" "$actual_finalize"
  exit 5
fi
printf 'GATE13_PREFLIGHT repo=%s head=%s wheel=%s harness=%s engine=%s qmm=%s probe_md5=%s fixed_g11_probe_md5=%s finalizer_md5=%s packed_word_output=0 recipe_index=0 digest_match=true\n' "$REPO" "$actual_head" "$actual_wheel" "$actual_harness" "$actual_engine" "$actual_qmm" "$actual_probe" "$actual_g11" "$actual_finalize" | tee "$OUT/preflight.log"
: >"$OUT/session.log"
START_EPOCH=$(date +%s)
SESSION_BOUND=1800
printf 'GATE13_START iso=%s head=%s wheel=%s harness=%s engine=%s qmm=%s probe_md5=%s processes=35 faces=7 samples_per_face=5 reps_per_process=2 cold_policy=rep0_retained_and_excluded recipe=rocblas_f32_solution_index_0 packed_word_output=0 output_gate=disabled session_bound=%s expected_result_files=35 digest_match=true\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$actual_head" "$actual_wheel" "$actual_harness" "$actual_engine" "$actual_qmm" "$actual_probe" "$SESSION_BOUND" | tee -a "$OUT/session.log"
run_rc=0
stop=0
run_sample() {
  face=$1; model=$2; window=$3; sample=$4
  now=$(date +%s); elapsed=$((now-START_EPOCH)); remaining=$((SESSION_BOUND-elapsed))
  if [ "$remaining" -lt 1 ]; then printf 'GATE13_ABORT session_bound iso=%s elapsed_s=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$elapsed" | tee -a "$OUT/session.log"; stop=1; run_rc=1; return 1; fi
  bound=180; if [ "$remaining" -lt "$bound" ]; then bound=$remaining; fi
  dir="$OUT/$face/sample$sample"; mkdir -p "$dir"
  export R70_REPS=2 R70_GEN_TOKENS="$window" R70_BINARY_SOURCE="GATE13_${face}_${sample}" R70_ENGINE_CHANGE=GATE13_DUAL_RULER
  printf 'GATE13_SAMPLE_START iso=%s face=%s sample=%s window=%s bound_s=%s recipe=rocblas_f32_solution_index_0\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$face" "$sample" "$window" "$bound" | tee -a "$OUT/session.log"
  timeout "$bound" "$PY" "$PROBE" "$face" "$model" "$dir" unprofiled >"$dir/log" 2>&1
  probe_rc=$?
  json="$dir/$face-unprofiled.json"
  finalize_rc=1
  if [ -f "$json" ]; then
    python3 "$FINALIZE" "$json" "$dir/log" "$OUT/session.log" "$face" "$sample" "$window" >>"$OUT/session.log" 2>&1
    finalize_rc=$?
  else
    run_rc=1
  fi
  valid=false
  if [ -f "$json" ]; then valid=$(python3 -c 'import json,sys; print(str(json.load(open(sys.argv[1])).get("gate10_valid", False)).lower())' "$json"); fi
  printf 'GATE13_SAMPLE_DONE iso=%s face=%s sample=%s probe_rc=%s finalize_rc=%s result_file=%s valid=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$face" "$sample" "$probe_rc" "$finalize_rc" "$([ -f "$json" ] && echo true || echo false)" "$valid" | tee -a "$OUT/session.log"
  if [ "$finalize_rc" -ne 0 ]; then run_rc=1; fi
  return 0
}
run_face() {
  face=$1; model=$2; window=$3
  printf 'GATE13_FACE_START iso=%s face=%s window=%s samples=5\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$face" "$window" | tee -a "$OUT/session.log"
  for sample in 0 1 2 3 4; do
    run_sample "$face" "$model" "$window" "$sample" || true
    if [ "$stop" -ne 0 ]; then break; fi
  done
  files=$(find "$OUT/$face" -type f -name '*-unprofiled.json' 2>/dev/null | wc -l)
  printf 'GATE13_FACE_DONE iso=%s face=%s result_files=%s expected=5\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$face" "$files" | tee -a "$OUT/session.log"
  if [ "$stop" -ne 0 ]; then return 1; fi
  return 0
}
while IFS='|' read -r face model window; do
  run_face "$face" "$model" "$window" || break
done <<SPECS
llama32-3b|$HOME/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e|475
phi4-mini|$HOME/models/Phi-4-mini-instruct-q8full|512
mistral-7b|$HOME/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5|300
llama31-8b|$HOME/.cache/huggingface/hub/models--mlx-community--Llama-3.1-8B-Instruct-4bit/snapshots/90215b22ec18e72f623dde2ea7af4097025160e2|463
gemma-4-e4b|$HOME/models/gemma-4-e4b-it-4bit|512
qwen35-4b|$HOME/models/Qwen3.5-4B-4bit|512
nemotron-e4b|$HOME/models/Nemotron-3.5-Bolt-E4B-4bit|512
SPECS
result_files=$(find "$OUT" -type f -name '*-unprofiled.json' | wc -l)
printf 'GATE13_DONE iso=%s elapsed_s=%s rc=%s result_files=%s expected_result_files=35 stop=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(( $(date +%s)-START_EPOCH ))" "$run_rc" "$result_files" "$stop" | tee -a "$OUT/session.log"
exit "$run_rc"
