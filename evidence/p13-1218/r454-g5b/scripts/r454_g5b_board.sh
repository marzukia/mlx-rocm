#!/bin/bash
set -u
MODE=${R454_G5B_BOARD_MODE:-full}
if [ "$MODE" = smoke ]; then
  OUT=${R454_G5B_BOARD_SMOKE_OUT:-<VAR_TMP>/r454-g5b-board-smoke-output}
  EXPECTED=2
else
  OUT=${R454_G5B_BOARD_OUT:-<VAR_TMP>/r454-g5b-board-output}
  EXPECTED=18
fi
TOOLS=<TOOLS>
PROBE=$TOOLS/r454_g5b_board_probe.py
PINS=$TOOLS/expected_pins.json
PY=$HOME/.venvs/mlx-rocm-p13/bin/python
SITE=$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
REPO=<VAR_TMP>/r454-g5b-tree
DEP=<DEP>
WHEEL=ef04c7be047fa4be0ae8148d7ec4338d
PHI4=$HOME/models/Phi-4-mini-instruct-q8full
MISTRAL=$HOME/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5
GEMMA=$HOME/models/gemma-4-e4b-it-4bit
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo 'R454-G5B-BOARD-ABORT output exists'; exit 2; fi
mkdir -p "$OUT"
exec 9>><VAR_TMP>/gpu.lock.1
if ! flock -n 9; then echo 'R454-G5B-BOARD-ABORT gpu lock held'; exit 4; fi
printf '%s\n' 'r454-g5b-board-protocol' >&9
ulimit -c 0
export HOME TMPDIR=<VAR_TMP> XDG_CACHE_HOME=<VAR_TMP>/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
export MLX_ROCM_PREFILL_CACHE_RELEASE=0 MLX_GDN_FUSE_MODEL=1 MLX_ROCM_F32_LOGITS=1 MLX_ROCM_LAST_POS_DEBUG=0
export R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$WHEEL" R70_OUTPUT_GATE=1 R70_REQUIRE_RESIDENCY=0 R446_DECODE=0 R454_BUILD_FINGERPRINT="$WHEEL"
export PYTHONPATH="$REPO/python:$DEP:$SITE"
unset MLX_ROCM_LAST_POS_LOGITS MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES MLX_ROCM_QMM_DEQUANT_CACHE_SIZE MLX_QMV_NO_WIDE MLX_ROCM_QMM_PATH_TRACE
ACTUAL_HEAD=$(git -C "$REPO" rev-parse HEAD)
ACTUAL_WHEEL=$(md5sum "$REPO/python/mlx/lib/libmlx.so" | cut -d' ' -f1)
ACTUAL_HARNESS=$(md5sum "$REPO/harness/f32_logits.py" | cut -d' ' -f1)
if [ "$ACTUAL_HEAD" != 069c73830fd4f0934d30cd62e6b04948c85556e4 ] || [ "$ACTUAL_WHEEL" != "$WHEEL" ] || [ "$ACTUAL_HARNESS" != 80cda9160219d6d3a02b53aad8b9b230 ]; then printf 'R454-G5B-BOARD-ABORT provenance head=%s wheel=%s harness=%s\n' "$ACTUAL_HEAD" "$ACTUAL_WHEEL" "$ACTUAL_HARNESS"; exit 5; fi
: >"$OUT/session.log"
START_EPOCH=$(date +%s)
SESSION_BOUND=${R454_G5B_BOARD_BOUND:-1200}
if [ "$MODE" = smoke ]; then REPS=1; GEN=8; else REPS=6; GEN=512; fi
printf 'R454_G5B_BOARD_START iso=%s mode=%s head=%s wheel_md5=%s harness_md5=%s probe_md5=%s packed_arms=2 faces=3 pairs_per_face=3 reps=%s generation_tokens=%s decode_tokens=%s session_bound=%s expected_result_files=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$MODE" "$ACTUAL_HEAD" "$ACTUAL_WHEEL" "$ACTUAL_HARNESS" "$(md5sum "$PROBE" | cut -d' ' -f1)" "$REPS" "$GEN" "$((GEN-1))" "$SESSION_BOUND" "$EXPECTED" | tee -a "$OUT/session.log"
run_rc=0
run_arm() {
  face=$1; model=$2; pair=$3; arm=$4; packed=$5
  dir="$OUT/$face/pair$pair/$arm"; mkdir -p "$dir"
  now=$(date +%s); elapsed=$((now-START_EPOCH)); remaining=$((SESSION_BOUND-elapsed))
  if [ "$remaining" -lt 1 ]; then printf 'R454_G5B_BOARD_ABORT session_bound elapsed_s=%s\n' "$elapsed" | tee -a "$OUT/session.log"; run_rc=1; return 1; fi
  bound=300
  if [ "$remaining" -lt "$bound" ]; then bound=$remaining; fi
  export R70_REPS="$REPS" R70_GEN_TOKENS="$GEN" R70_BINARY_SOURCE="R454_G5B_${arm}" R70_ENGINE_CHANGE="R454_G5B_PACKED_${packed}" MLX_ROCM_PACKED_WORD_OUTPUT="$packed"
  printf 'R454_G5B_BOARD_ARM_START face=%s pair=%s arm=%s packed=%s generation_tokens=%s decode_tokens=%s reps=%s bound_s=%s wheel_md5=%s head=%s\n' "$face" "$pair" "$arm" "$packed" "$GEN" "$((GEN-1))" "$REPS" "$bound" "$ACTUAL_WHEEL" "$ACTUAL_HEAD" | tee -a "$OUT/session.log"
  timeout "$bound" "$PY" "$PROBE" "$face" "$model" "$dir" unprofiled >"$dir/log" 2>&1
  rc=$?
  json="$dir/$face-unprofiled.json"
  if [ -f "$json" ]; then
    python3 - "$face" "$json" "$PINS" >>"$OUT/session.log" 2>&1 <<'PY'
import json,sys
face,result_path,pins_path=sys.argv[1:]
d=json.load(open(result_path)); p=json.load(open(pins_path))[face]['pr']; out=d.get('output_gate',{})
checks={'stream_8':out.get('stream_sha')==p['stream_8'],'logits_sha256':out.get('logits_sha256')==p['logits_sha256'],'tokens_8':out.get('generated_token_ids')==p['tokens_8']}
print('R454_G5B_BOARD_COMPARE face=%s checks=%s actual_stream=%s expected_stream=%s actual_logits=%s expected_logits=%s' % (face,checks,out.get('stream_sha'),p['stream_8'],out.get('logits_sha256'),p['logits_sha256']))
sys.exit(0 if checks['stream_8'] and checks['tokens_8'] else 2)
PY
    if [ "$?" -ne 0 ]; then rc=2; fi
  else
    rc=1
  fi
  files=$(find "$dir" -maxdepth 1 -type f -name '*.json' | wc -l)
  printf 'R454_G5B_BOARD_ARM_DONE face=%s pair=%s arm=%s rc=%s result_files=%s wheel_md5=%s\n' "$face" "$pair" "$arm" "$rc" "$files" "$ACTUAL_WHEEL" | tee -a "$OUT/session.log"
  if [ "$rc" -ne 0 ] || [ "$files" -ne 1 ]; then run_rc=1; return 1; fi
  return 0
}
if [ "$MODE" = smoke ]; then
  run_arm phi4-mini "$PHI4" 0 packed1 1 || true
  if [ "$run_rc" -eq 0 ]; then run_arm phi4-mini "$PHI4" 0 packed0 0 || true; fi
else
  stop=0
  while IFS='|' read -r face model; do
    for pair in 0 1 2; do
      if [ "$pair" = 1 ]; then arms='packed0 packed1'; else arms='packed1 packed0'; fi
      for arm in $arms; do
        if [ "$arm" = packed1 ]; then packed=1; else packed=0; fi
        run_arm "$face" "$model" "$pair" "$arm" "$packed" || { stop=1; break; }
      done
      if [ "$stop" -ne 0 ]; then break; fi
    done
    if [ "$stop" -ne 0 ]; then break; fi
  done <<SPECS
phi4-mini|$PHI4
mistral-7b|$MISTRAL
gemma-4-e4b|$GEMMA
SPECS
fi
elapsed=$(( $(date +%s)-START_EPOCH ))
result_files=$(find "$OUT" -type f -name '*.json' | wc -l)
printf 'R454_G5B_BOARD_DONE iso=%s elapsed_s=%s rc=%s result_files=%s expected_result_files=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$elapsed" "$run_rc" "$result_files" "$EXPECTED" | tee -a "$OUT/session.log"
if [ "$run_rc" -ne 0 ] || [ "$result_files" -ne "$EXPECTED" ]; then exit 1; fi
exit 0
