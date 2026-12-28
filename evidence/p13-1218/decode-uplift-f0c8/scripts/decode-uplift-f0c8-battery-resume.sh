#!/bin/bash
set -u -o pipefail
BASE=/var/tmp/decode-uplift-f0c8
CURRENT_OUT=$BASE/battery
FINAL_OUT=$BASE/battery-final
PROBE=/var/tmp/r453c-4645/r452_decode_probe.py
PY=<HOME>/.venvs/mlx-rocm-p13/bin/python
PROMPTS=/var/tmp/r453c-floor/prompts
CURRENT_TREE=/var/tmp/pr39-full-git-20261228
CURRENT_SITE=/var/tmp/pr39-full-venv-2/lib/python3.14/site-packages
CURRENT_MD5=b86f30ec5071bd42b29398f738d87a84
FINAL_TREE=$BASE/tree-final
FINAL_SITE=<HOME>/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
FINAL_MD5=23c5d178d906c00925044208dc6e97d0
LOG=$BASE/battery-resume-session.log
if [ ! -f "$PROBE" ] || [ ! -x "$PY" ]; then echo 'BATTERY_RESUME_ABORT missing probe or python'; exit 6; fi
mkdir -p "$CURRENT_OUT" "$FINAL_OUT"
exec 9>>/var/tmp/gpu.lock.1
if ! flock -n 9; then echo 'BATTERY_RESUME_ABORT gpu lock held'; exit 4; fi
printf '%s\n' decode-uplift-f0c8-battery-resume >&9
ulimit -c 0
export HOME=<HOME> TMPDIR=/var/tmp XDG_CACHE_HOME=/var/tmp/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export ROCR_VISIBLE_DEVICES=0 TRANSFORMERS_NO_ADVISORY_WARNINGS=1
export MLX_ROCM_PREFILL_CACHE_RELEASE=0 MLX_GDN_FUSE_MODEL=1
export MLX_ROCM_F32_LOGITS=1 MLX_ROCM_PACKED_WORD_OUTPUT=1
export R70_REPS=6 R70_OUTPUT_GATE=1 R70_REQUIRE_RESIDENCY=0 R446_DECODE=1
unset MLX_QMV_NO_WIDE MLX_ROCM_LAST_POS_LOGITS MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES MLX_ROCM_QMM_DEQUANT_CACHE_SIZE MLX_ROCM_QMM_PATH_TRACE MLX_ROCM_DEQUANT_F32_PIN
printf 'BATTERY_RESUME_START iso=%s probe_md5=%s target_processes_per_arm=5 new_pairs=3,4\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(md5sum "$PROBE" | cut -d' ' -f1)" >>"$LOG"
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
  face=$1; pair=$2; arm=$3
  if [ "$arm" = current ]; then
    tree=$CURRENT_TREE; site=$CURRENT_SITE; md5=$CURRENT_MD5; out=$CURRENT_OUT
  else
    tree=$FINAL_TREE; site=$FINAL_SITE; md5=$FINAL_MD5; out=$FINAL_OUT
  fi
  model=$(model_for "$face") || exit 5
  dir="$out/$face/pair$pair-$arm"
  result="$dir/$face-unprofiled.json"
  if [ -f "$result" ] && jq -e '.valid == true and .complete == true' "$result" >/dev/null 2>&1; then
    printf 'BATTERY_RESUME_ARM_SKIP iso=%s face=%s pair=%s arm=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$face" "$pair" "$arm" >>"$LOG"
    return 0
  fi
  mkdir -p "$dir"
  export PYTHONPATH="$tree/python:/var/tmp/r446-python:$site"
  export R70_REPO="$tree" R70_EXPECTED_SO_MD5="$md5" R70_BINARY_SOURCE="DECODE_UPLIFT_F0C8_RESUME_$arm"
  export R70_GEN_TOKENS=$(tokens_for "$face") R140_PROMPT_JSON="$PROMPTS/$face.json"
  printf 'BATTERY_RESUME_ARM_START iso=%s face=%s pair=%s arm=%s wheel_md5=%s gen_tokens=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$face" "$pair" "$arm" "$md5" "$R70_GEN_TOKENS" >>"$LOG"
  timeout 300 "$PY" "$PROBE" "$face" "$model" "$dir" unprofiled >"$dir/probe.log" 2>&1
  rc=$?
  printf 'BATTERY_RESUME_ARM_DONE iso=%s face=%s pair=%s arm=%s rc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$face" "$pair" "$arm" "$rc" >>"$LOG"
  return 0
}
for face in gemma-4-e4b llama31-8b nemotron-e4b qwen35-4b llama32-3b mistral-7b phi4-mini; do
  for pair in 3 4; do
    if [ $((pair % 2)) -eq 1 ]; then arms='current final'; else arms='final current'; fi
    for arm in $arms; do run_arm "$face" "$pair" "$arm"; done
  done
done
printf 'BATTERY_RESUME_DONE iso=%s current_files=%s final_files=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(find "$CURRENT_OUT" -name '*-unprofiled.json' -type f | wc -l)" "$(find "$FINAL_OUT" -name '*-unprofiled.json' -type f | wc -l)" >>"$LOG"
cat "$LOG"
