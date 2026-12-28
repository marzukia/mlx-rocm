#!/bin/bash
set -u -o pipefail
BASE=/var/tmp/decode-uplift-f0c8
OUT=$BASE/battery-final
PROBE=/var/tmp/r453c-4645/r452_decode_probe.py
PY=<HOME>/.venvs/mlx-rocm-p13/bin/python
PROMPTS=/var/tmp/r453c-floor/prompts
TREE=$BASE/tree-final
SITE=<HOME>/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
MD5=23c5d178d906c00925044208dc6e97d0
if [ ! -f "$PROBE" ] || [ ! -x "$PY" ]; then echo 'FINAL_BATTERY_ABORT missing probe or python'; exit 6; fi
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo 'FINAL_BATTERY_ABORT output exists'; exit 2; fi
mkdir -p "$OUT"
exec 9>>/var/tmp/gpu.lock.1
if ! flock -n 9; then echo 'FINAL_BATTERY_ABORT gpu lock held'; exit 4; fi
printf '%s\n' decode-uplift-f0c8-final-battery >&9
ulimit -c 0
export HOME=<HOME> TMPDIR=/var/tmp XDG_CACHE_HOME=/var/tmp/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export ROCR_VISIBLE_DEVICES=0 TRANSFORMERS_NO_ADVISORY_WARNINGS=1
export MLX_ROCM_PREFILL_CACHE_RELEASE=0 MLX_GDN_FUSE_MODEL=1
export MLX_ROCM_F32_LOGITS=1 MLX_ROCM_PACKED_WORD_OUTPUT=1
export R70_REPS=6 R70_OUTPUT_GATE=1 R70_REQUIRE_RESIDENCY=0 R446_DECODE=1
unset MLX_QMV_NO_WIDE MLX_ROCM_LAST_POS_LOGITS MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES MLX_ROCM_QMM_DEQUANT_CACHE_SIZE MLX_ROCM_QMM_PATH_TRACE MLX_ROCM_DEQUANT_F32_PIN
: >"$OUT/session.log"
printf 'FINAL_BATTERY_START iso=%s probe_md5=%s faces=7 pairs=3 reps=6 cold_excluded=1\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(md5sum "$PROBE" | cut -d' ' -f1)" | tee -a "$OUT/session.log"
model_for() {
  case "$1" in
    gemma-4-e4b) echo <HOME>/models/gemma-4-e4b-it-4bit ;;
    llama31-8b) echo <HOME>/.cache/huggingface/hub/models--mlx-community--Llama-3.1-8B-Instruct-4bit/snapshots/90215b22ec18e72f623dde2ea7af4097025160e2 ;;
    llama32-3b) echo <HOME>/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e ;;
    mistral-7b) echo <HOME>/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5 ;;
    nemotron-e4b) echo <HOME>/models/Nemotron-3.5-Bolt-E4B-4bit ;;
    phi4-mini) echo <HOME>/models/Phi-4-mini-instruct-q8full ;;
    qwen35-4b) echo <HOME>/models/Qwen3.5-4B-4bit ;;
    *) return 1 ;;
  esac
}
tokens_for() {
  case "$1" in
    gemma-4-e4b|nemotron-e4b|phi4-mini|qwen35-4b) echo 512 ;;
    llama31-8b) echo 463 ;;
    llama32-3b) echo 475 ;;
    mistral-7b) echo 300 ;;
    *) return 1 ;;
  esac
}
run_arm() {
  face=$1; pair=$2
  model=$(model_for "$face") || exit 5
  dir="$OUT/$face/pair$pair-final"
  if [ -f "$dir/$face-unprofiled.json" ] && jq -e '.valid == true and .complete == true' "$dir/$face-unprofiled.json" >/dev/null 2>&1; then
    printf 'FINAL_BATTERY_ARM_SKIP iso=%s face=%s pair=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$face" "$pair" | tee -a "$OUT/session.log"
    return 0
  fi
  mkdir -p "$dir"
  export PYTHONPATH="$TREE/python:/var/tmp/r446-python:$SITE"
  export R70_REPO="$TREE" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE=DECODE_UPLIFT_F0C8_FINAL
  export R70_GEN_TOKENS=$(tokens_for "$face") R140_PROMPT_JSON="$PROMPTS/$face.json"
  printf 'FINAL_BATTERY_ARM_START iso=%s face=%s pair=%s wheel_md5=%s gen_tokens=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$face" "$pair" "$MD5" "$R70_GEN_TOKENS" | tee -a "$OUT/session.log"
  timeout 300 "$PY" "$PROBE" "$face" "$model" "$dir" unprofiled >"$dir/probe.log" 2>&1
  rc=$?
  printf 'FINAL_BATTERY_ARM_DONE iso=%s face=%s pair=%s rc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$face" "$pair" "$rc" | tee -a "$OUT/session.log"
  if [ "$rc" -ne 0 ]; then exit "$rc"; fi
}
for face in gemma-4-e4b llama31-8b nemotron-e4b qwen35-4b llama32-3b mistral-7b phi4-mini; do
  for pair in 0 1 2; do run_arm "$face" "$pair"; done
done
printf 'FINAL_BATTERY_DONE iso=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$OUT/session.log"
