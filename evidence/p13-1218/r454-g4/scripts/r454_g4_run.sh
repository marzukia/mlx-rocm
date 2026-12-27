#!/bin/bash
set -u
OUT=${R454_G4_OUT:-<OUT_ATTEMPT1>}
TOOLS=${R454_G4_TOOLS:-<TOOLS>}
PROBE=$TOOLS/r452_decode_probe.py
MISTRAL_PROBE=$TOOLS/r454_g4_probe.py
PY=$HOME/.venvs/mlx-rocm-p13/bin/python
SITE=$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
REPO=<REPO>
WHEEL=7561f76800808802b65e8e639e4d7b42
SESSION_BOUND=${R454_G4_SESSION_BOUND:-600}
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo 'R454-G4-ABORT output exists'; exit 2; fi
mkdir -p "$OUT"
exec 9>><VAR_TMP>/gpu.lock.1
if ! flock -n 9; then echo 'R454-G4-ABORT gpu lock held'; exit 4; fi
printf '%s\n' 'r454-g4-prompt-and-estimator' >&9
ulimit -c 0
export HOME TMPDIR=<VAR_TMP> XDG_CACHE_HOME=<VAR_TMP>/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
export MLX_ROCM_PREFILL_CACHE_RELEASE=0 MLX_GDN_FUSE_MODEL=1 MLX_ROCM_PACKED_WORD_OUTPUT=0 MLX_ROCM_F32_LOGITS=1
export R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$WHEEL" R70_BINARY_SOURCE=${R454_G4_SOURCE:-R454_G4} R70_ENGINE_CHANGE=NONE R70_OUTPUT_GATE=0 R70_REQUIRE_RESIDENCY=1 R70_REPS=6
export PYTHONPATH="$REPO/python:<DEP>:$SITE"
unset MLX_ROCM_LAST_POS_LOGITS MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES MLX_ROCM_QMM_DEQUANT_CACHE_SIZE
ACTUAL_HEAD=$(git -C "$REPO" rev-parse HEAD)
ACTUAL_WHEEL=$(md5sum "$REPO/python/mlx/lib/libmlx.so" | cut -d' ' -f1)
if [ "$ACTUAL_HEAD" != 5708a0027ab31b2afe987d608d0153f8447451f5 ] || [ "$ACTUAL_WHEEL" != "$WHEEL" ]; then printf 'R454-G4-ABORT provenance head=%s wheel=%s\n' "$ACTUAL_HEAD" "$ACTUAL_WHEEL"; exit 5; fi
PROBE_MD5=$(md5sum "$PROBE" | cut -d' ' -f1)
MISTRAL_PROBE_MD5=$(md5sum "$MISTRAL_PROBE" | cut -d' ' -f1)
: >"$OUT/session.log"
START_EPOCH=$(date +%s)
printf 'R454_G4_START iso=%s source_head=%s wheel_md5=%s probe_md5=%s mistral_probe_md5=%s faces=7 reps_per_face=6 prompt_window=1 mistral_decode_window=32 session_bound=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$ACTUAL_HEAD" "$ACTUAL_WHEEL" "$PROBE_MD5" "$MISTRAL_PROBE_MD5" "$SESSION_BOUND" | tee -a "$OUT/session.log"
run_rc=0
run_face() {
  face=$1
  model=$2
  probe=$3
  gen=$4
  decode_mode=$5
  direct=$6
  dir="$OUT/$face"; mkdir -p "$dir"
  now=$(date +%s); elapsed=$((now-START_EPOCH)); remaining=$((SESSION_BOUND-elapsed))
  if [ "$remaining" -lt 1 ]; then printf 'R454_G4_ABORT session_bound face=%s elapsed_s=%s\n' "$face" "$elapsed" | tee -a "$OUT/session.log"; run_rc=1; return; fi
  bound=120
  if [ "$remaining" -lt "$bound" ]; then bound=$remaining; fi
  export R70_GEN_TOKENS="$gen" R446_DECODE="$decode_mode" R454_DIRECT_DECODE="$direct"
  printf 'R454_G4_ARM_START face=%s generation_tokens=%s decode_mode=%s direct_decode=%s bound_s=%s wheel_md5=%s\n' "$face" "$gen" "$decode_mode" "$direct" "$bound" "$ACTUAL_WHEEL" | tee -a "$OUT/session.log"
  timeout "$bound" "$PY" "$probe" "$face" "$model" "$dir" unprofiled >"$dir/log" 2>&1
  rc=$?
  files=$(find "$dir" -maxdepth 1 -type f -name '*.json' | wc -l)
  printf 'R454_G4_ARM_DONE face=%s rc=%s result_files=%s\n' "$face" "$rc" "$files" | tee -a "$OUT/session.log"
  if [ "$rc" -ne 0 ] || [ "$files" -ne 1 ]; then run_rc=1; fi
}
run_face llama32-3b mlx-community/Llama-3.2-3B-Instruct-4bit "$PROBE" 1 0 0
run_face phi4-mini "$HOME/models/Phi-4-mini-instruct-q8full" "$PROBE" 1 0 0
run_face mistral-7b "$HOME/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5" "$MISTRAL_PROBE" 32 1 1
run_face llama31-8b mlx-community/Llama-3.1-8B-Instruct-4bit "$PROBE" 1 0 0
run_face gemma-4-e4b "$HOME/models/gemma-4-e4b-it-4bit" "$PROBE" 1 0 0
run_face qwen35-4b "$HOME/models/Qwen3.5-4B-4bit" "$PROBE" 1 0 0
run_face nemotron-e4b "$HOME/models/Nemotron-3.5-Bolt-E4B-4bit" "$PROBE" 1 0 0
elapsed=$(( $(date +%s)-START_EPOCH ))
result_files=$(find "$OUT" -type f -name '*.json' | wc -l)
printf 'R454_G4_DONE iso=%s elapsed_s=%s rc=%s result_files=%s expected_result_files=7\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$elapsed" "$run_rc" "$result_files" | tee -a "$OUT/session.log"
exit "$run_rc"
