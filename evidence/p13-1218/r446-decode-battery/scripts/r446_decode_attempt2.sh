#!/bin/bash
set -u
OUT=/var/tmp/r446-decode-output-attempt2
REPO=/var/tmp/r446-main
DEP=/var/tmp/r446-python
TOOLS=/var/tmp/r446-tools
PROBE=$TOOLS/r446_decode_probe.py
PY="$HOME/.venvs/mlx-rocm-p13/bin/python"
SITE="$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages"
EXPECTED_HEAD=5708a0027ab31b2afe987d608d0153f8447451f5
EXPECTED_WHEEL=7561f76800808802b65e8e639e4d7b42
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo 'R446-ABORT output exists'; exit 2; fi
mkdir -p "$OUT"
exec 9>>/var/tmp/gpu.lock.1
if ! flock -n 9; then echo 'R446-ABORT gpu lock held'; exit 4; fi
printf '%s\n' 'r446-decode-battery' >&9
ulimit -c 0
export HOME TMPDIR=/var/tmp XDG_CACHE_HOME=/var/tmp/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
export PYTHONPATH="$REPO/python:$DEP:$SITE"
export R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$EXPECTED_WHEEL" R70_BINARY_SOURCE=R446_decode R70_ENGINE_CHANGE=R446_DECODE
export R70_REPS=11 R70_OUTPUT_GATE=0 R70_REQUIRE_RESIDENCY=1 R446_DECODE=1
export MLX_ROCM_PREFILL_CACHE_RELEASE=0 MLX_GDN_FUSE_MODEL=1
ACTUAL_HEAD=$(git -C "$REPO" rev-parse HEAD)
ACTUAL_WHEEL=$(md5sum "$REPO/python/mlx/lib/libmlx.so" | cut -d' ' -f1)
if [ "$ACTUAL_HEAD" != "$EXPECTED_HEAD" ] || [ "$ACTUAL_WHEEL" != "$EXPECTED_WHEEL" ]; then echo "R446-ABORT provenance head=$ACTUAL_HEAD wheel=$ACTUAL_WHEEL"; exit 5; fi
PROBE_MD5=$(md5sum "$PROBE" | cut -d' ' -f1)
: > "$OUT/SESSION.log"
START_EPOCH=$(date +%s)
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
printf 'R446_START iso=%s source_head=%s wheel_md5=%s probe_md5=%s faces=7 reps_per_face=11 cold_excluded=1 steady_reps=10 session_bound=900\n' "$START_ISO" "$ACTUAL_HEAD" "$ACTUAL_WHEEL" "$PROBE_MD5" | tee -a "$OUT/SESSION.log"
run_rc=0
while IFS='|' read -r face model gen; do
  now=$(date +%s); elapsed=$((now-START_EPOCH))
  if [ "$elapsed" -ge 900 ]; then printf 'R446-ABORT session bound face=%s elapsed_s=%s\n' "$face" "$elapsed" | tee -a "$OUT/SESSION.log"; run_rc=1; break; fi
  remaining=$((900-elapsed)); bound=180
  if [ "$remaining" -lt "$bound" ]; then bound=$remaining; fi
  if [ "$bound" -lt 1 ]; then bound=1; fi
  dir="$OUT/$face"; mkdir -p "$dir"
  export R70_GEN_TOKENS="$gen"
  printf 'R446_ARM_START face=%s gen_n=%s bound_s=%s wheel_md5=%s probe_md5=%s dir=%s\n' "$face" "$gen" "$bound" "$ACTUAL_WHEEL" "$PROBE_MD5" "$dir" | tee -a "$OUT/SESSION.log"
  timeout "$bound" "$PY" "$PROBE" "$face" "$model" "$dir" unprofiled >"$dir/log" 2>&1
  rc=$?
  files=$(find "$dir" -maxdepth 1 -type f -name '*-unprofiled-rep*.json' | wc -l)
  malloc_values=$(grep -o 'malloc_failures=[0-9]*' "$dir/log" 2>/dev/null | sort -u | tr '\n' ' ')
  printf 'R446_ARM_DONE face=%s rc=%s files=%s expected_files=11 malloc_values=%s\n' "$face" "$rc" "$files" "$malloc_values" | tee -a "$OUT/SESSION.log"
  if [ "$rc" -ne 0 ]; then run_rc=1; break; fi
done <<SPECS
llama32-3b|$HOME/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e|475
phi4-mini|$HOME/models/Phi-4-mini-instruct-q8full|512
mistral-7b|$HOME/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5|300
llama31-8b|$HOME/.cache/huggingface/hub/models--mlx-community--Llama-3.1-8B-Instruct-4bit/snapshots/90215b22ec18e72f623dde2ea7af4097025160e2|463
gemma-4-e4b|$HOME/models/gemma-4-e4b-it-4bit|512
qwen35-4b|$HOME/models/Qwen3.5-4B-4bit|512
nemotron-e4b|$HOME/models/Nemotron-3.5-Bolt-E4B-4bit|512
SPECS
elapsed=$(( $(date +%s)-START_EPOCH ))
total_files=$(find "$OUT" -type f -name '*-unprofiled-rep*.json' | wc -l)
summary_files=$(find "$OUT" -type f -name '*-unprofiled.json' | wc -l)
printf 'R446_DONE iso=%s elapsed_s=%s rc=%s per_run_files=%s expected_per_run_files=77 summary_files=%s expected_summary_files=7\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$elapsed" "$run_rc" "$total_files" "$summary_files" | tee -a "$OUT/SESSION.log"
exit "$run_rc"
