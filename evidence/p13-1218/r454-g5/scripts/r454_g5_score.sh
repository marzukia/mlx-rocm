#!/bin/bash
set -u
OUT=${R454_G5_SCORE_OUT:-<VAR_TMP>/r454-g5-score-output}
TOOLS=<TOOLS>
PROBE=$TOOLS/r452_decode_probe.py
PINS=$TOOLS/expected_pins.json
PY=$HOME/.venvs/mlx-rocm-p13/bin/python
SITE=$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
REPO=<CAND_REPO>
DEP=<DEP>
WHEEL=274d0b6fc61ba705245c648601538801
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo 'R454-G5-SCORE-ABORT output exists'; exit 2; fi
mkdir -p "$OUT"
exec 9>><VAR_TMP>/gpu.lock.1
if ! flock -n 9; then echo 'R454-G5-SCORE-ABORT gpu lock held'; exit 4; fi
printf '%s\n' 'r454-g5-score-gate' >&9
ulimit -c 0
export HOME TMPDIR=<VAR_TMP> XDG_CACHE_HOME=<VAR_TMP>/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
export MLX_ROCM_PREFILL_CACHE_RELEASE=0 MLX_GDN_FUSE_MODEL=1 MLX_ROCM_PACKED_WORD_OUTPUT=0 MLX_ROCM_F32_LOGITS=1
export R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$WHEEL" R70_BINARY_SOURCE=R454_G5_SCORE R70_ENGINE_CHANGE=R454_G5_WIDE_FLOAT32 R70_REPS=2 R70_GEN_TOKENS=8 R70_OUTPUT_GATE=1 R70_REQUIRE_RESIDENCY=1 R446_DECODE=1
export PYTHONPATH="$REPO/python:$DEP:$SITE"
unset MLX_ROCM_LAST_POS_LOGITS MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES MLX_ROCM_QMM_DEQUANT_CACHE_SIZE
ACTUAL_HEAD=$(git -C "$REPO" rev-parse HEAD)
ACTUAL_WHEEL=$(md5sum "$REPO/python/mlx/lib/libmlx.so" | cut -d' ' -f1)
if [ "$ACTUAL_HEAD" != 5708a0027ab31b2afe987d608d0153f8447451f5 ] || [ "$ACTUAL_WHEEL" != "$WHEEL" ]; then printf 'R454-G5-SCORE-ABORT provenance head=%s wheel=%s\n' "$ACTUAL_HEAD" "$ACTUAL_WHEEL"; exit 5; fi
PROBE_MD5=$(md5sum "$PROBE" | cut -d' ' -f1)
: >"$OUT/session.log"
START_EPOCH=$(date +%s)
printf 'R454_G5_SCORE_START iso=%s source_head=%s wheel_md5=%s probe_md5=%s faces=2 reps=2 generation_tokens=8 answer_key=pr\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$ACTUAL_HEAD" "$ACTUAL_WHEEL" "$PROBE_MD5" | tee -a "$OUT/session.log"
run_rc=0
run_face() {
  face=$1
  model=$2
  dir="$OUT/$face"; mkdir -p "$dir"
  printf 'R454_G5_SCORE_ARM_START face=%s bound_s=120 wheel_md5=%s\n' "$face" "$ACTUAL_WHEEL" | tee -a "$OUT/session.log"
  timeout 120 "$PY" "$PROBE" "$face" "$model" "$dir" unprofiled >"$dir/log" 2>&1
  rc=$?
  json="$dir/$face-unprofiled.json"
  if [ "$rc" -eq 0 ] && [ -f "$json" ]; then
    python3 - "$face" "$json" "$PINS" >>"$OUT/session.log" 2>&1 <<'PY'
import json,sys
face,result_path,pins_path=sys.argv[1:]
d=json.load(open(result_path)); p=json.load(open(pins_path))[face]['pr']; out=d.get('output_gate',{})
checks={'stream_8':out.get('stream_sha')==p['stream_8'],'logits_sha256':out.get('logits_sha256')==p['logits_sha256'],'tokens_8':out.get('generated_token_ids')==p['tokens_8']}
print('R454_G5_SCORE_COMPARE face=%s checks=%s actual_stream=%s expected_stream=%s actual_logits=%s expected_logits=%s' % (face,checks,out.get('stream_sha'),p['stream_8'],out.get('logits_sha256'),p['logits_sha256']))
sys.exit(0 if all(checks.values()) else 2)
PY
    rc=$?
  elif [ ! -f "$json" ]; then rc=1; fi
  printf 'R454_G5_SCORE_ARM_DONE face=%s rc=%s result_files=%s\n' "$face" "$rc" "$(find "$dir" -maxdepth 1 -type f -name '*.json' | wc -l)" | tee -a "$OUT/session.log"
  if [ "$rc" -ne 0 ]; then run_rc=1; return 1; fi
  return 0
}
run_face phi4-mini "$HOME/models/Phi-4-mini-instruct-q8full" || true
if [ "$run_rc" -eq 0 ]; then run_face mistral-7b "$HOME/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5" || true; fi
elapsed=$(( $(date +%s)-START_EPOCH ))
result_files=$(find "$OUT" -type f -name '*.json' | wc -l)
printf 'R454_G5_SCORE_DONE iso=%s elapsed_s=%s rc=%s result_files=%s expected_result_files=2\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$elapsed" "$run_rc" "$result_files" | tee -a "$OUT/session.log"
exit "$run_rc"
