#!/bin/bash
set -u
OUT=/var/tmp/r450-output
PROBE=/var/tmp/r450-tools/r450_decode_probe.py
PY=$HOME/.venvs/mlx-rocm-p13/bin/python
SITE=$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
CONTROL=/var/tmp/r446-main
CANDIDATE=/var/tmp/r450-candidate
CONTROL_WHEEL=7561f76800808802b65e8e639e4d7b42
CANDIDATE_WHEEL=12f75a993fd75f7d383a052674b660ff
PHI4=$HOME/models/Phi-4-mini-instruct-q8full
MISTRAL=$HOME/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5
if [ -e "$OUT/output" ] && [ -n "$(ls -A "$OUT/output" 2>/dev/null)" ]; then echo 'R450-ABORT output gate output exists'; exit 2; fi
mkdir -p "$OUT/output"
exec 9>>/var/tmp/gpu.lock.1
if ! flock -n 9; then echo 'R450-ABORT gpu lock held'; exit 4; fi
printf '%s\n' 'r450-output-gate' >&9
ulimit -c 0
export HOME TMPDIR=/var/tmp XDG_CACHE_HOME=/var/tmp/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
export MLX_ROCM_PREFILL_CACHE_RELEASE=0 MLX_GDN_FUSE_MODEL=1 MLX_ROCM_LAST_POS_DEBUG=1
: >"$OUT/output/SESSION.log"
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
printf 'R450_OUTPUT_START iso=%s probe_md5=%s\n' "$START_ISO" "$(md5sum "$PROBE" | cut -d' ' -f1)" | tee -a "$OUT/output/SESSION.log"
run_arm() {
  face=$1; model=$2; arm=$3; repo=$4; wheel=$5; packed=$6
  dir="$OUT/output/$face/$arm"
  mkdir -p "$dir"
  export R70_REPO="$repo" R70_EXPECTED_SO_MD5="$wheel" R70_BINARY_SOURCE=R450_output
  export R70_ENGINE_CHANGE="$arm" R70_REPS=1 R70_GEN_TOKENS=1 R70_OUTPUT_GATE=1
  export R70_REQUIRE_RESIDENCY=1 R446_DECODE=0 MLX_ROCM_PACKED_WORD_OUTPUT="$packed"
  export PYTHONPATH="$repo/python:/var/tmp/r446-python:$SITE"
  printf 'R450_OUTPUT_ARM_START face=%s arm=%s packed=%s repo=%s wheel=%s\n' "$face" "$arm" "$packed" "$repo" "$wheel" | tee -a "$OUT/output/SESSION.log"
  timeout 180 "$PY" "$PROBE" "$face" "$model" "$dir" unprofiled >"$dir/log" 2>&1
  rc=$?
  printf 'R450_OUTPUT_ARM_DONE face=%s arm=%s rc=%s log=%s\n' "$face" "$arm" "$rc" "$dir/log" | tee -a "$OUT/output/SESSION.log"
  return "$rc"
}
run_rc=0
run_arm phi4-mini "$PHI4" control "$CONTROL" "$CONTROL_WHEEL" 0 || run_rc=1
run_arm phi4-mini "$PHI4" candidate "$CANDIDATE" "$CANDIDATE_WHEEL" 1 || run_rc=1
run_arm mistral-7b "$MISTRAL" candidate "$CANDIDATE" "$CANDIDATE_WHEEL" 1 || run_rc=1
run_arm mistral-7b "$MISTRAL" control "$CONTROL" "$CONTROL_WHEEL" 0 || run_rc=1
printf 'R450_OUTPUT_DONE iso=%s rc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$run_rc" | tee -a "$OUT/output/SESSION.log"
exit "$run_rc"
