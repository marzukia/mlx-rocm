#!/bin/bash
set -u
OUT=${R454_G5_TIMING_OUT:-<VAR_TMP>/r454-g5-timing-output}
TOOLS=<TOOLS>
PROBE=$TOOLS/r452_decode_probe.py
PINS=$TOOLS/expected_pins.json
PY=$HOME/.venvs/mlx-rocm-p13/bin/python
SITE=$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
DEP=<DEP>
CAND_REPO=<CAND_REPO>
CTRL_REPO=<REPO>
CAND_WHEEL=274d0b6fc61ba705245c648601538801
CTRL_WHEEL=7561f76800808802b65e8e639e4d7b42
SESSION_BOUND=${R454_G5_TIMING_BOUND:-900}
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo 'R454-G5-TIMING-ABORT output exists'; exit 2; fi
mkdir -p "$OUT"
exec 9>><VAR_TMP>/gpu.lock.1
if ! flock -n 9; then echo 'R454-G5-TIMING-ABORT gpu lock held'; exit 4; fi
printf '%s\n' 'r454-g5-board-timing' >&9
ulimit -c 0
export HOME TMPDIR=<VAR_TMP> XDG_CACHE_HOME=<VAR_TMP>/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
export MLX_ROCM_PREFILL_CACHE_RELEASE=0 MLX_GDN_FUSE_MODEL=1 MLX_ROCM_PACKED_WORD_OUTPUT=0 MLX_ROCM_F32_LOGITS=1
export R70_REPS=6 R70_OUTPUT_GATE=1 R70_REQUIRE_RESIDENCY=1 R446_DECODE=1
unset MLX_ROCM_LAST_POS_LOGITS MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES MLX_ROCM_QMM_DEQUANT_CACHE_SIZE
CAND_HEAD=$(git -C "$CAND_REPO" rev-parse HEAD)
CTRL_HEAD=$(git -C "$CTRL_REPO" rev-parse HEAD)
ACTUAL_CAND_WHEEL=$(md5sum "$CAND_REPO/python/mlx/lib/libmlx.so" | cut -d' ' -f1)
ACTUAL_CTRL_WHEEL=$(md5sum "$CTRL_REPO/python/mlx/lib/libmlx.so" | cut -d' ' -f1)
if [ "$CAND_HEAD" != 5708a0027ab31b2afe987d608d0153f8447451f5 ] || [ "$CTRL_HEAD" != 5708a0027ab31b2afe987d608d0153f8447451f5 ] || [ "$ACTUAL_CAND_WHEEL" != "$CAND_WHEEL" ] || [ "$ACTUAL_CTRL_WHEEL" != "$CTRL_WHEEL" ]; then printf 'R454-G5-TIMING-ABORT provenance candidate=%s/%s control=%s/%s\n' "$CAND_HEAD" "$ACTUAL_CAND_WHEEL" "$CTRL_HEAD" "$ACTUAL_CTRL_WHEEL"; exit 5; fi
PROBE_MD5=$(md5sum "$PROBE" | cut -d' ' -f1)
: >"$OUT/session.log"
START_EPOCH=$(date +%s)
printf 'R454_G5_TIMING_START iso=%s candidate_head=%s candidate_wheel=%s control_head=%s control_wheel=%s probe_md5=%s faces=3 pairs_per_face=3 arms_per_pair=2 reps=6 cold_excluded=1 steady_per_arm=5 session_bound=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$CAND_HEAD" "$ACTUAL_CAND_WHEEL" "$CTRL_HEAD" "$ACTUAL_CTRL_WHEEL" "$PROBE_MD5" "$SESSION_BOUND" | tee -a "$OUT/session.log"
run_rc=0
run_arm() {
  face=$1; model=$2; pair=$3; arm=$4; gen=$5
  if [ "$arm" = candidate ]; then repo=$CAND_REPO; wheel=$CAND_WHEEL; source=R454_G5_TIMING_CANDIDATE; change=R454_G5_WIDE_FLOAT32; fingerprint=$CAND_WHEEL; else repo=$CTRL_REPO; wheel=$CTRL_WHEEL; source=R454_G5_TIMING_CONTROL; change=NONE; fingerprint=$CTRL_WHEEL; fi
  dir="$OUT/$face/pair$pair/$arm"; mkdir -p "$dir"
  now=$(date +%s); elapsed=$((now-START_EPOCH)); remaining=$((SESSION_BOUND-elapsed))
  if [ "$remaining" -lt 1 ]; then printf 'R454_G5_TIMING_ABORT session_bound face=%s pair=%s arm=%s elapsed_s=%s\n' "$face" "$pair" "$arm" "$elapsed" | tee -a "$OUT/session.log"; return 1; fi
  bound=180
  if [ "$remaining" -lt "$bound" ]; then bound=$remaining; fi
  export R70_REPO="$repo" R70_EXPECTED_SO_MD5="$wheel" R70_BINARY_SOURCE="$source" R70_ENGINE_CHANGE="$change" R70_GEN_TOKENS="$gen" R454_BUILD_FINGERPRINT="$fingerprint"
  export PYTHONPATH="$repo/python:$DEP:$SITE"
  printf 'R454_G5_TIMING_ARM_START face=%s pair=%s arm=%s generation_tokens=%s bound_s=%s wheel_md5=%s repo_head=%s\n' "$face" "$pair" "$arm" "$gen" "$bound" "$wheel" "$(git -C "$repo" rev-parse HEAD)" | tee -a "$OUT/session.log"
  timeout "$bound" "$PY" "$PROBE" "$face" "$model" "$dir" unprofiled >"$dir/log" 2>&1
  rc=$?
  json="$dir/$face-unprofiled.json"
  if [ "$rc" -eq 0 ] && [ -f "$json" ]; then
    python3 - "$face" "$json" "$PINS" >>"$OUT/session.log" 2>&1 <<'PY'
import json,sys
face,result_path,pins_path=sys.argv[1:]
d=json.load(open(result_path)); p=json.load(open(pins_path))[face]['pr']; out=d.get('output_gate',{})
checks={'stream_8':out.get('stream_sha')==p['stream_8'],'logits_sha256':out.get('logits_sha256')==p['logits_sha256'],'tokens_8':out.get('generated_token_ids')==p['tokens_8']}
print('R454_G5_TIMING_COMPARE face=%s pair_arm=%s checks=%s actual_stream=%s expected_stream=%s actual_logits=%s expected_logits=%s' % (face,sys.argv[1],checks,out.get('stream_sha'),p['stream_8'],out.get('logits_sha256'),p['logits_sha256']))
sys.exit(0 if all(checks.values()) else 2)
PY
    rc=$?
  elif [ ! -f "$json" ]; then rc=1; fi
  printf 'R454_G5_TIMING_ARM_DONE face=%s pair=%s arm=%s rc=%s result_files=%s wheel_md5=%s\n' "$face" "$pair" "$arm" "$rc" "$(find "$dir" -maxdepth 1 -type f -name '*.json' | wc -l)" "$wheel" | tee -a "$OUT/session.log"
  if [ "$rc" -ne 0 ]; then return 1; fi
  return 0
}
run_pair() {
  face=$1; model=$2; gen=$3
  run_arm "$face" "$model" 0 candidate "$gen" || return 1
  run_arm "$face" "$model" 0 control "$gen" || return 1
  run_arm "$face" "$model" 1 control "$gen" || return 1
  run_arm "$face" "$model" 1 candidate "$gen" || return 1
  run_arm "$face" "$model" 2 candidate "$gen" || return 1
  run_arm "$face" "$model" 2 control "$gen" || return 1
  return 0
}
while IFS='|' read -r face model gen; do
  run_pair "$face" "$model" "$gen" || { run_rc=1; break; }
done <<SPECS
phi4-mini|$HOME/models/Phi-4-mini-instruct-q8full|512
mistral-7b|$HOME/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5|300
gemma-4-e4b|$HOME/models/gemma-4-e4b-it-4bit|512
SPECS
elapsed=$(( $(date +%s)-START_EPOCH ))
result_files=$(find "$OUT" -type f -name '*.json' | wc -l)
printf 'R454_G5_TIMING_DONE iso=%s elapsed_s=%s rc=%s result_files=%s expected_result_files=18\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$elapsed" "$run_rc" "$result_files" | tee -a "$OUT/session.log"
exit "$run_rc"
