#!/bin/bash
set -u
OUT=${R454_G5_FOLLOWUP_OUT:-<VAR_TMP>/r454-g5-followup-output}
TOOLS=<TOOLS>
BOARD_PROBE=$TOOLS/r452_decode_probe.py
SLOPE_PROBE=$TOOLS/r454_g4_probe.py
PINS=$TOOLS/expected_pins.json
PY=$HOME/.venvs/mlx-rocm-p13/bin/python
SITE=$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
REPO=<REPO>
DEP=<DEP>
WHEEL=7561f76800808802b65e8e639e4d7b42
PHI4=$HOME/models/Phi-4-mini-instruct-q8full
MISTRAL=$HOME/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo 'R454-G5-FOLLOWUP-ABORT output exists'; exit 2; fi
mkdir -p "$OUT"
exec 9>><VAR_TMP>/gpu.lock.1
if ! flock -n 9; then echo 'R454-G5-FOLLOWUP-ABORT gpu lock held'; exit 4; fi
printf '%s\n' 'r454-g5-followup-gate5a-and-slope' >&9
ulimit -c 0
export HOME TMPDIR=<VAR_TMP> XDG_CACHE_HOME=<VAR_TMP>/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
export MLX_ROCM_PREFILL_CACHE_RELEASE=0 MLX_GDN_FUSE_MODEL=1 MLX_ROCM_PACKED_WORD_OUTPUT=0
export R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$WHEEL" R70_OUTPUT_GATE=1 R70_REQUIRE_RESIDENCY=1 R446_DECODE=1
export PYTHONPATH="$REPO/python:$DEP:$SITE"
unset MLX_ROCM_LAST_POS_LOGITS MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES MLX_ROCM_QMM_DEQUANT_CACHE_SIZE
ACTUAL_WHEEL=$(md5sum "$REPO/python/mlx/lib/libmlx.so" | cut -d' ' -f1)
ACTUAL_HEAD=$(git -C "$REPO" rev-parse HEAD)
if [ "$ACTUAL_WHEEL" != "$WHEEL" ] || [ "$ACTUAL_HEAD" != 5708a0027ab31b2afe987d608d0153f8447451f5 ]; then printf 'R454-G5-FOLLOWUP-ABORT provenance head=%s wheel=%s\n' "$ACTUAL_HEAD" "$ACTUAL_WHEEL"; exit 5; fi
: >"$OUT/session.log"
START_EPOCH=$(date +%s)
printf 'R454_G5_FOLLOWUP_START iso=%s head=%s wheel_md5=%s board_probe_md5=%s slope_probe_md5=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$ACTUAL_HEAD" "$ACTUAL_WHEEL" "$(md5sum "$BOARD_PROBE" | cut -d' ' -f1)" "$(md5sum "$SLOPE_PROBE" | cut -d' ' -f1)" | tee -a "$OUT/session.log"
run_probe() {
  name=$1; probe=$2; face=$3; model=$4; gen=$5; source=$6; change=$7; route_flag=$8
  dir="$OUT/$name"; mkdir -p "$dir"
  export R70_GEN_TOKENS="$gen" R70_REPS=6 R70_BINARY_SOURCE="$source" R70_ENGINE_CHANGE="$change"
  if [ "$route_flag" = off ]; then export MLX_QMV_NO_WIDE=1; else unset MLX_QMV_NO_WIDE; fi
  export MLX_ROCM_F32_LOGITS=1
  printf 'R454_G5_FOLLOWUP_ARM_START name=%s face=%s generation_tokens=%s decode_tokens=%s reps=6 cold_excluded=1 rig=1 route=%s wheel_md5=%s head=%s\n' "$name" "$face" "$gen" "$((gen-1))" "$route_flag" "$ACTUAL_WHEEL" "$ACTUAL_HEAD" | tee -a "$OUT/session.log"
  timeout 240 "$PY" "$probe" "$face" "$model" "$dir" unprofiled >"$dir/log" 2>&1
  rc=$?
  json="$dir/$face-unprofiled.json"
  if [ -f "$json" ]; then
    python3 - "$face" "$json" "$PINS" >>"$OUT/session.log" 2>&1 <<'PY'
import json,sys
face,result_path,pins_path=sys.argv[1:]
d=json.load(open(result_path)); p=json.load(open(pins_path))[face]['pr']; out=d.get('output_gate',{})
checks={'stream_8':out.get('stream_sha')==p['stream_8'],'logits_sha256':out.get('logits_sha256')==p['logits_sha256'],'tokens_8':out.get('generated_token_ids')==p['tokens_8']}
print('R454_G5_FOLLOWUP_COMPARE name=%s face=%s checks=%s actual_stream=%s expected_stream=%s actual_logits=%s expected_logits=%s' % (sys.argv[1],face,checks,out.get('stream_sha'),p['stream_8'],out.get('logits_sha256'),p['logits_sha256']))
sys.exit(0 if all(checks.values()) else 2)
PY
    compare_rc=$?
    if [ "$compare_rc" -ne 0 ]; then rc=$compare_rc; fi
  else
    rc=1
  fi
  files=$(find "$dir" -maxdepth 1 -type f -name '*.json' | wc -l)
  printf 'R454_G5_FOLLOWUP_ARM_DONE name=%s rc=%s result_files=%s wheel_md5=%s\n' "$name" "$rc" "$files" "$ACTUAL_WHEEL" | tee -a "$OUT/session.log"
  if [ "$rc" -ne 0 ] || [ "$files" -ne 1 ]; then return 1; fi
  return 0
}
run_rc=0
if ! run_probe gate5a-phi4-rig-on-route-off "$BOARD_PROBE" phi4-mini "$PHI4" 512 R454_G5A R454_G5A_RIG_ON_ROUTE_OFF off; then run_rc=1; fi
if [ "$run_rc" -eq 0 ]; then
  if ! run_probe slope-mistral-32 "$SLOPE_PROBE" mistral-7b "$MISTRAL" 32 R454_G5_SLOPE R454_G5_WINDOW_SLOPE on; then run_rc=1; fi
fi
if [ "$run_rc" -eq 0 ]; then
  if ! run_probe slope-mistral-63 "$SLOPE_PROBE" mistral-7b "$MISTRAL" 63 R454_G5_SLOPE R454_G5_WINDOW_SLOPE on; then run_rc=1; fi
fi
elapsed=$(( $(date +%s)-START_EPOCH ))
result_files=$(find "$OUT" -type f -name '*.json' | wc -l)
printf 'R454_G5_FOLLOWUP_DONE iso=%s elapsed_s=%s rc=%s result_files=%s expected_result_files=3\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$elapsed" "$run_rc" "$result_files" | tee -a "$OUT/session.log"
exit "$run_rc"
