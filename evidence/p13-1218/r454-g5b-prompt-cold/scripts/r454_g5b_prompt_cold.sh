#!/bin/bash
set -u
OUT=<VAR_TMP>/r454-g5b-prompt-cold-output
TOOLS=<TOOLS>
PROBE=$TOOLS/r454_g5b_board_probe.py
PINS=$TOOLS/expected_pins.json
PY=$HOME/.venvs/mlx-rocm-p13/bin/python
SITE=$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
REPO=<VAR_TMP>/r454-g5b-tree
DEP=<DEP>
HEAD=069c73830fd4f0934d30cd62e6b04948c85556e4
WHEEL=ef04c7be047fa4be0ae8148d7ec4338d
HARNESS=80cda9160219d6d3a02b53aad8b9b230
PHI4=$HOME/models/Phi-4-mini-instruct-q8full
GEMMA=$HOME/models/gemma-4-e4b-it-4bit
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo 'R454-G5B-PROMPT-COLD-ABORT output exists'; exit 2; fi
mkdir -p "$OUT"
exec 9>><VAR_TMP>/gpu.lock.1
if ! flock -n 9; then echo 'R454-G5B-PROMPT-COLD-ABORT gpu lock held'; exit 4; fi
printf '%s\n' 'r454-g5b-ruling-4511-prompt-cold' >&9
ulimit -c 0
export HOME TMPDIR=<VAR_TMP> XDG_CACHE_HOME=<VAR_TMP>/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
export MLX_ROCM_PREFILL_CACHE_RELEASE=0 MLX_GDN_FUSE_MODEL=1 MLX_ROCM_F32_LOGITS=1 MLX_ROCM_LAST_POS_DEBUG=0
export R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$WHEEL" R70_REPS=4 R70_GEN_TOKENS=8 R70_OUTPUT_GATE=1 R70_REQUIRE_RESIDENCY=0 R446_DECODE=0 R454_BUILD_FINGERPRINT="$WHEEL"
export PYTHONPATH="$REPO/python:$DEP:$SITE"
unset MLX_ROCM_LAST_POS_LOGITS MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES MLX_ROCM_QMM_DEQUANT_CACHE_SIZE MLX_QMV_NO_WIDE MLX_ROCM_QMM_PATH_TRACE
actual_head=$(git -C "$REPO" rev-parse HEAD)
actual_wheel=$(md5sum "$REPO/python/mlx/lib/libmlx.so" | cut -d' ' -f1)
actual_harness=$(md5sum "$REPO/harness/f32_logits.py" | cut -d' ' -f1)
if [ "$actual_head" != "$HEAD" ] || [ "$actual_wheel" != "$WHEEL" ] || [ "$actual_harness" != "$HARNESS" ]; then printf 'R454_G5B_PROMPT_COLD_ABORT head=%s wheel=%s harness=%s\n' "$actual_head" "$actual_wheel" "$actual_harness"; exit 5; fi
: >"$OUT/session.log"
START_EPOCH=$(date +%s)
SESSION_BOUND=240
printf 'R454_G5B_PROMPT_COLD_START iso=%s head=%s wheel=%s harness=%s probe_md5=%s processes=4 faces=phi4-mini,gemma-4-e4b packed_arms=0,1 generation_tokens=8 reps=4 cold_policy=rep0_excluded_from_steady_retained_in_reps session_bound=%s expected_result_files=4\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$actual_head" "$actual_wheel" "$actual_harness" "$(md5sum "$PROBE" | cut -d' ' -f1)" "$SESSION_BOUND" | tee -a "$OUT/session.log"
run_rc=0
run_arm() {
  local face=$1 model=$2 packed=$3 label=$4
  local dir="$OUT/$face/$label" now elapsed remaining bound rc json files
  mkdir -p "$dir"
  now=$(date +%s); elapsed=$((now-START_EPOCH)); remaining=$((SESSION_BOUND-elapsed))
  if [ "$remaining" -lt 1 ]; then printf 'R454_G5B_PROMPT_COLD_ABORT session_bound elapsed_s=%s\n' "$elapsed" | tee -a "$OUT/session.log"; run_rc=1; return 1; fi
  bound=90; if [ "$remaining" -lt "$bound" ]; then bound=$remaining; fi
  export R70_BINARY_SOURCE="R454_G5B_PROMPT_COLD_$label" R70_ENGINE_CHANGE="R454_G5B_PROMPT_COLD_$label" MLX_ROCM_PACKED_WORD_OUTPUT="$packed"
  printf 'R454_G5B_PROMPT_COLD_ARM_START face=%s arm=%s packed=%s bound_s=%s\n' "$face" "$label" "$packed" "$bound" | tee -a "$OUT/session.log"
  timeout "$bound" "$PY" "$PROBE" "$face" "$model" "$dir" unprofiled >"$dir/log" 2>&1
  rc=$?
  json="$dir/$face-unprofiled.json"
  if [ -f "$json" ]; then
    python3 - "$face" "$json" "$PINS" >>"$OUT/session.log" 2>&1 <<'PY'
import json,sys
face,result_path,pins_path=sys.argv[1:]
d=json.load(open(result_path)); p=json.load(open(pins_path))[face]['pr']; out=d.get('output_gate',{})
checks={'stream_8':out.get('stream_sha')==p['stream_8'],'tokens_8':out.get('generated_token_ids')==p['tokens_8']}
print('R454_G5B_PROMPT_COLD_COMPARE face=%s checks=%s actual_stream=%s expected_stream=%s actual_logits=%s expected_logits=%s' % (face,checks,out.get('stream_sha'),p['stream_8'],out.get('logits_sha256'),p['logits_sha256']))
sys.exit(0 if all(checks.values()) else 2)
PY
    if [ "$?" -ne 0 ]; then rc=2; fi
  else
    rc=1
  fi
  files=$(find "$dir" -maxdepth 1 -type f -name '*.json' | wc -l)
  printf 'R454_G5B_PROMPT_COLD_ARM_DONE face=%s arm=%s rc=%s result_files=%s wheel=%s\n' "$face" "$label" "$rc" "$files" "$WHEEL" | tee -a "$OUT/session.log"
  if [ "$rc" -ne 0 ] || [ "$files" -ne 1 ]; then run_rc=1; return 1; fi
  return 0
}
run_arm phi4-mini "$PHI4" 0 control || run_rc=1
if [ "$run_rc" -eq 0 ]; then run_arm phi4-mini "$PHI4" 1 candidate || run_rc=1; fi
if [ "$run_rc" -eq 0 ]; then run_arm gemma-4-e4b "$GEMMA" 0 control || run_rc=1; fi
if [ "$run_rc" -eq 0 ]; then run_arm gemma-4-e4b "$GEMMA" 1 candidate || run_rc=1; fi
elapsed=$(( $(date +%s)-START_EPOCH ))
result_files=$(find "$OUT" -type f -name '*.json' | wc -l)
printf 'R454_G5B_PROMPT_COLD_DONE iso=%s elapsed_s=%s rc=%s result_files=%s expected_result_files=4\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$elapsed" "$run_rc" "$result_files" | tee -a "$OUT/session.log"
if [ "$run_rc" -ne 0 ] || [ "$result_files" -ne 4 ]; then exit 1; fi
exit 0
