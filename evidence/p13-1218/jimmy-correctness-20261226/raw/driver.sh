#!/bin/bash
set -u
OUT=<VAR_TMP>/jimmy-inline-seven-r1
PROBE=<VAR_TMP>/jimmy_inline_probe.py
PY=<VAR_TMP>/jimmy-inline-venv/bin/python
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo 'INLINE_ABORT output exists'; exit 2; fi
mkdir -p "$OUT"
exec 9>><VAR_TMP>/gpu.lock.1
if ! flock -n 9; then echo 'INLINE_ABORT gpu lock held'; exit 4; fi
printf '%s\n' 'jimmy-inline-seven-r1' >&9
export HOME=<HOME> TMPDIR=<VAR_TMP> XDG_CACHE_HOME=<VAR_TMP>/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
export MLX_ROCM_PREFILL_CACHE_RELEASE=0 MLX_GDN_FUSE_MODEL=1 MLX_ROCM_F32_LOGITS=1 MLX_ROCM_LAST_POS_DEBUG=1
export MLX_ROCM_GEMM_F32_SOLUTION_INDEX=0 MLX_ROCM_GEMM_F32_BATCHED_SOLUTION_INDEX=0 MLX_ROCM_PACKED_WORD_OUTPUT=0
unset MLX_ROCM_LAST_POS_LOGITS MLX_QMV_NO_WIDE MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES MLX_ROCM_QMM_DEQUANT_CACHE_SIZE MLX_ROCM_QMM_PATH_TRACE MLX_ROCM_DEQUANT_F32_PIN
printf 'INLINE_START iso=%s python=%s probe=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$PY" "$PROBE" | tee "$OUT/session.log"
run_face() {
  face=$1; model=$2; bound=$3
  mkdir -p "$OUT/$face"
  printf 'INLINE_FACE_START face=%s iso=%s bound_s=%s\n' "$face" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$bound" | tee -a "$OUT/session.log"
  timeout "$bound" "$PY" "$PROBE" "$face" "$model" "$OUT/$face" >"$OUT/$face/log" 2>&1
  rc=$?
  printf 'INLINE_FACE_DONE face=%s rc=%s iso=%s\n' "$face" "$rc" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$OUT/session.log"
  return 0
}
run_face llama32-3b <HOME>/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e 360
run_face phi4-mini <HOME>/models/Phi-4-mini-instruct-q8full 360
run_face mistral-7b <HOME>/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5 300
run_face llama31-8b <HOME>/.cache/huggingface/hub/models--mlx-community--Llama-3.1-8B-Instruct-4bit/snapshots/90215b22ec18e72f623dde2ea7af4097025160e2 360
run_face gemma-4-e4b <HOME>/models/gemma-4-e4b-it-4bit 360
run_face qwen35-4b <HOME>/models/Qwen3.5-4B-4bit 360
run_face nemotron-e4b <HOME>/models/Nemotron-3.5-Bolt-E4B-4bit 360
printf 'INLINE_DRIVER_DONE iso=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$OUT/session.log"
