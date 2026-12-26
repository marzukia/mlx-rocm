#!/bin/bash
set -u
OUT=<VAR_TMP>/r454-g5b-wheel-control-output
TOOLS=<TOOLS>
PROBE=$TOOLS/r454_g5b_board_probe.py
PINS=$TOOLS/expected_pins.json
PY=$HOME/.venvs/mlx-rocm-p13/bin/python
SITE=$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
BOARD_REPO=<REPO>
CAND_REPO=<VAR_TMP>/r454-g5b-tree
DEP=<DEP>
BOARD_HEAD=5708a0027ab31b2afe987d608d0153f8447451f5
BOARD_WHEEL=7561f76800808802b65e8e639e4d7b42
BOARD_HARNESS=d671a0cee1edbd6e3c4f79e594760ac2
CAND_HEAD=069c73830fd4f0934d30cd62e6b04948c85556e4
CAND_WHEEL=ef04c7be047fa4be0ae8148d7ec4338d
CAND_HARNESS=80cda9160219d6d3a02b53aad8b9b230
PHI4=$HOME/models/Phi-4-mini-instruct-q8full
MISTRAL=$HOME/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5
GEMMA=$HOME/models/gemma-4-e4b-it-4bit
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo 'R454-G5B-WHEEL-CONTROL-ABORT output exists'; exit 2; fi
mkdir -p "$OUT"
exec 9>><VAR_TMP>/gpu.lock.1
if ! flock -n 9; then echo 'R454-G5B-WHEEL-CONTROL-ABORT gpu lock held'; exit 4; fi
printf '%s\n' 'r454-g5b-ruling-4510-wheel-control' >&9
ulimit -c 0
export HOME TMPDIR=<VAR_TMP> XDG_CACHE_HOME=<VAR_TMP>/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
export MLX_ROCM_PREFILL_CACHE_RELEASE=0 MLX_GDN_FUSE_MODEL=1 MLX_ROCM_F32_LOGITS=1 MLX_ROCM_LAST_POS_DEBUG=0
export R70_REPS=6 R70_GEN_TOKENS=512 R70_OUTPUT_GATE=1 R70_REQUIRE_RESIDENCY=0 R446_DECODE=0
unset MLX_ROCM_LAST_POS_LOGITS MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES MLX_ROCM_QMM_DEQUANT_CACHE_SIZE MLX_QMV_NO_WIDE MLX_ROCM_QMM_PATH_TRACE
check_tree() {
  repo=$1; expected_head=$2; expected_wheel=$3; expected_harness=$4
  actual_head=$(git -C "$repo" rev-parse HEAD)
  actual_wheel=$(md5sum "$repo/python/mlx/lib/libmlx.so" | cut -d' ' -f1)
  actual_harness=$(md5sum "$repo/harness/f32_logits.py" | cut -d' ' -f1)
  if [ "$actual_head" != "$expected_head" ] || [ "$actual_wheel" != "$expected_wheel" ] || [ "$actual_harness" != "$expected_harness" ]; then
    printf 'R454_G5B_WHEEL_CONTROL_ABORT repo=%s head=%s wheel=%s harness=%s\n' "$repo" "$actual_head" "$actual_wheel" "$actual_harness"
    return 1
  fi
  return 0
}
if ! check_tree "$BOARD_REPO" "$BOARD_HEAD" "$BOARD_WHEEL" "$BOARD_HARNESS" || ! check_tree "$CAND_REPO" "$CAND_HEAD" "$CAND_WHEEL" "$CAND_HARNESS"; then exit 5; fi
: >"$OUT/session.log"
START_EPOCH=$(date +%s)
SESSION_BOUND=600
printf 'R454_G5B_WHEEL_CONTROL_START iso=%s board_head=%s board_wheel=%s candidate_head=%s candidate_wheel=%s probe_md5=%s processes=4 generation_tokens=512 decode_tokens=511 reps=6 session_bound=%s expected_result_files=4\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$BOARD_HEAD" "$BOARD_WHEEL" "$CAND_HEAD" "$CAND_WHEEL" "$(md5sum "$PROBE" | cut -d' ' -f1)" "$SESSION_BOUND" | tee -a "$OUT/session.log"
run_rc=0
run_arm() {
  face=$1; model=$2; repo=$3; wheel=$4; packed=$5; label=$6
  dir="$OUT/$face/$label"; mkdir -p "$dir"
  now=$(date +%s); elapsed=$((now-START_EPOCH)); remaining=$((SESSION_BOUND-elapsed))
  if [ "$remaining" -lt 1 ]; then printf 'R454_G5B_WHEEL_CONTROL_ABORT session_bound elapsed_s=%s\n' "$elapsed" | tee -a "$OUT/session.log"; run_rc=1; return 1; fi
  bound=300; if [ "$remaining" -lt "$bound" ]; then bound=$remaining; fi
  export R70_REPO="$repo" R70_EXPECTED_SO_MD5="$wheel" R70_BINARY_SOURCE="R454_G5B_WHEEL_CONTROL_$label" R70_ENGINE_CHANGE="R454_G5B_WHEEL_CONTROL_$label" R454_BUILD_FINGERPRINT="$wheel" MLX_ROCM_PACKED_WORD_OUTPUT="$packed"
  export PYTHONPATH="$repo/python:$DEP:$SITE"
  printf 'R454_G5B_WHEEL_CONTROL_ARM_START face=%s arm=%s packed=%s wheel=%s bound_s=%s\n' "$face" "$label" "$packed" "$wheel" "$bound" | tee -a "$OUT/session.log"
  timeout "$bound" "$PY" "$PROBE" "$face" "$model" "$dir" unprofiled >"$dir/log" 2>&1
  rc=$?
  json="$dir/$face-unprofiled.json"
  if [ -f "$json" ]; then
    python3 - "$face" "$json" "$PINS" >>"$OUT/session.log" 2>&1 <<'PY'
import json,sys
face,result_path,pins_path=sys.argv[1:]
d=json.load(open(result_path)); p=json.load(open(pins_path))[face]['pr']; out=d.get('output_gate',{})
checks={'stream_8':out.get('stream_sha')==p['stream_8'],'tokens_8':out.get('generated_token_ids')==p['tokens_8']}
print('R454_G5B_WHEEL_CONTROL_COMPARE face=%s checks=%s actual_stream=%s expected_stream=%s actual_logits=%s expected_logits=%s' % (face,checks,out.get('stream_sha'),p['stream_8'],out.get('logits_sha256'),p['logits_sha256']))
sys.exit(0 if all(checks.values()) else 2)
PY
    if [ "$?" -ne 0 ]; then rc=2; fi
  else
    rc=1
  fi
  files=$(find "$dir" -maxdepth 1 -type f -name '*.json' | wc -l)
  printf 'R454_G5B_WHEEL_CONTROL_ARM_DONE face=%s arm=%s rc=%s result_files=%s wheel=%s\n' "$face" "$label" "$rc" "$files" "$wheel" | tee -a "$OUT/session.log"
  if [ "$rc" -ne 0 ] || [ "$files" -ne 1 ]; then run_rc=1; return 1; fi
  return 0
}
run_arm phi4-mini "$PHI4" "$BOARD_REPO" "$BOARD_WHEEL" 0 board-packed0 || run_rc=1
if [ "$run_rc" -eq 0 ]; then run_arm mistral-7b "$MISTRAL" "$BOARD_REPO" "$BOARD_WHEEL" 0 board-packed0 || run_rc=1; fi
if [ "$run_rc" -eq 0 ]; then run_arm gemma-4-e4b "$GEMMA" "$BOARD_REPO" "$BOARD_WHEEL" 0 board-packed0 || run_rc=1; fi
if [ "$run_rc" -eq 0 ]; then run_arm phi4-mini "$PHI4" "$CAND_REPO" "$CAND_WHEEL" 1 candidate-packed1-drift || run_rc=1; fi
elapsed=$(( $(date +%s)-START_EPOCH ))
result_files=$(find "$OUT" -type f -name '*.json' | wc -l)
printf 'R454_G5B_WHEEL_CONTROL_DONE iso=%s elapsed_s=%s rc=%s result_files=%s expected_result_files=4\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$elapsed" "$run_rc" "$result_files" | tee -a "$OUT/session.log"
if [ "$run_rc" -ne 0 ] || [ "$result_files" -ne 4 ]; then exit 1; fi
exit 0
