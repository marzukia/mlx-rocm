#!/bin/bash
set -u
OUT=${R454_G5_PACKED_DIAG_OUT:-<VAR_TMP>/r454-g5-packed-diagnostic-mistral-output}
TOOLS=<TOOLS>
PROBE=$TOOLS/r452_decode_probe.py
PY=$HOME/.venvs/mlx-rocm-p13/bin/python
SITE=$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
DEP=<DEP>
MODEL=$HOME/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5
CAND_REPO=<CAND_REPO>
CTRL_REPO=<REPO>
CAND_WHEEL=274d0b6fc61ba705245c648601538801
CTRL_WHEEL=7561f76800808802b65e8e639e4d7b42
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo 'R454-G5-PACKED-DIAG-ABORT output exists'; exit 2; fi
mkdir -p "$OUT"
exec 9>><VAR_TMP>/gpu.lock.1
if ! flock -n 9; then echo 'R454-G5-PACKED-DIAG-ABORT gpu lock held'; exit 4; fi
printf '%s\n' 'r454-g5-packed-mode-diagnostic-mistral' >&9
ulimit -c 0
export HOME TMPDIR=<VAR_TMP> XDG_CACHE_HOME=<VAR_TMP>/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
export MLX_ROCM_PREFILL_CACHE_RELEASE=0 MLX_GDN_FUSE_MODEL=1 MLX_ROCM_PACKED_WORD_OUTPUT=1 MLX_ROCM_F32_LOGITS=1 MLX_ROCM_QMM_PATH_TRACE=1
export R70_REPS=1 R70_GEN_TOKENS=8 R70_OUTPUT_GATE=0 R70_REQUIRE_RESIDENCY=0 R446_DECODE=1
unset MLX_ROCM_LAST_POS_LOGITS MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES MLX_ROCM_QMM_DEQUANT_CACHE_SIZE
: >"$OUT/session.log"
START_EPOCH=$(date +%s)
printf 'R454_G5_PACKED_DIAG_START iso=%s diagnostic=PACKED_WORD_OUTPUT_1 arms=3 reps=1 generation_tokens=8\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$OUT/session.log"
run_rc=0
run_arm() {
  name=$1; repo=$2; wheel=$3; route=$4
  dir="$OUT/$name"; mkdir -p "$dir"
  export R70_REPO="$repo" R70_EXPECTED_SO_MD5="$wheel" R70_BINARY_SOURCE="R454_G5_PACKED_DIAG_$name" R70_ENGINE_CHANGE=R454_G5_WIDE_FLOAT32
  export PYTHONPATH="$repo/python:$DEP:$SITE"
  if [ "$route" = off ]; then export MLX_QMV_NO_WIDE=1; else unset MLX_QMV_NO_WIDE; fi
  actual_head=$(git -C "$repo" rev-parse HEAD)
  actual_wheel=$(md5sum "$repo/python/mlx/lib/libmlx.so" | cut -d' ' -f1)
  if [ "$actual_head" != 5708a0027ab31b2afe987d608d0153f8447451f5 ] || [ "$actual_wheel" != "$wheel" ]; then printf 'R454_G5_PACKED_DIAG_ABORT name=%s head=%s wheel=%s\n' "$name" "$actual_head" "$actual_wheel" | tee -a "$OUT/session.log"; return 5; fi
  printf 'R454_G5_PACKED_DIAG_ARM_START name=%s repo_head=%s wheel_md5=%s route=%s packed_word_output=1\n' "$name" "$actual_head" "$actual_wheel" "$route" | tee -a "$OUT/session.log"
  timeout 120 "$PY" "$PROBE" mistral-7b "$MODEL" "$dir" unprofiled >"$dir/log" 2>&1
  rc=$?
  files=$(find "$dir" -maxdepth 1 -type f -name '*.json' | wc -l)
  printf 'R454_G5_PACKED_DIAG_ARM_DONE name=%s rc=%s result_files=%s wheel_md5=%s\n' "$name" "$rc" "$files" "$actual_wheel" | tee -a "$OUT/session.log"
  if [ "$rc" -ne 0 ] || [ "$files" -ne 1 ]; then return 1; fi
  return 0
}
run_arm candidate-on "$CAND_REPO" "$CAND_WHEEL" on || run_rc=1
if [ "$run_rc" -eq 0 ]; then run_arm candidate-off "$CAND_REPO" "$CAND_WHEEL" off || run_rc=1; fi
if [ "$run_rc" -eq 0 ]; then run_arm control-on "$CTRL_REPO" "$CTRL_WHEEL" on || run_rc=1; fi
elapsed=$(( $(date +%s)-START_EPOCH ))
result_files=$(find "$OUT" -type f -name '*.json' | wc -l)
printf 'R454_G5_PACKED_DIAG_DONE iso=%s elapsed_s=%s rc=%s result_files=%s expected_result_files=3\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$elapsed" "$run_rc" "$result_files" | tee -a "$OUT/session.log"
exit "$run_rc"
