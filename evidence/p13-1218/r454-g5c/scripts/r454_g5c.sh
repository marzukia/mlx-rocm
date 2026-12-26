#!/bin/bash
set -u
OUT=${R454_G5C_OUT:-<VAR_TMP>/r454-g5c-output}
TOOLS=<TOOLS>
PROBE=$TOOLS/r452_decode_probe.py
PINS=$TOOLS/expected_pins.json
PY=$HOME/.venvs/mlx-rocm-p13/bin/python
SITE=$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
REPO=<REPO>
DEP=<DEP>
WHEEL=7561f76800808802b65e8e639e4d7b42
MODEL=$HOME/models/Phi-4-mini-instruct-q8full
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo 'R454-G5C-ABORT output exists'; exit 2; fi
mkdir -p "$OUT"
exec 9>><VAR_TMP>/gpu.lock.1
if ! flock -n 9; then echo 'R454-G5C-ABORT gpu lock held'; exit 4; fi
printf '%s\n' 'r454-g5c-paired-route-read' >&9
ulimit -c 0
export HOME TMPDIR=<VAR_TMP> XDG_CACHE_HOME=<VAR_TMP>/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
export MLX_ROCM_PREFILL_CACHE_RELEASE=0 MLX_GDN_FUSE_MODEL=1 MLX_ROCM_PACKED_WORD_OUTPUT=0 MLX_ROCM_F32_LOGITS=1
export R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$WHEEL" R70_BINARY_SOURCE=R454_G5C R70_ENGINE_CHANGE=R454_G5C_RIG_ON
export R70_REPS=6 R70_GEN_TOKENS=512 R70_OUTPUT_GATE=1 R70_REQUIRE_RESIDENCY=1 R446_DECODE=1
export PYTHONPATH="$REPO/python:$DEP:$SITE"
unset MLX_ROCM_LAST_POS_LOGITS MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES MLX_ROCM_QMM_DEQUANT_CACHE_SIZE MLX_ROCM_QMM_PATH_TRACE MLX_ROCM_LAST_POS_DEBUG
ACTUAL_HEAD=$(git -C "$REPO" rev-parse HEAD)
ACTUAL_WHEEL=$(md5sum "$REPO/python/mlx/lib/libmlx.so" | cut -d' ' -f1)
if [ "$ACTUAL_HEAD" != 5708a0027ab31b2afe987d608d0153f8447451f5 ] || [ "$ACTUAL_WHEEL" != "$WHEEL" ]; then printf 'R454-G5C-ABORT provenance head=%s wheel=%s\n' "$ACTUAL_HEAD" "$ACTUAL_WHEEL"; exit 5; fi
: >"$OUT/session.log"
START_EPOCH=$(date +%s)
printf 'R454_G5C_START iso=%s head=%s wheel_md5=%s probe_md5=%s rig=1 packed_word_output=0 generation_tokens=512 decode_tokens=511 reps=6 cold_excluded=1 arms=2\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$ACTUAL_HEAD" "$ACTUAL_WHEEL" "$(md5sum "$PROBE" | cut -d' ' -f1)" | tee -a "$OUT/session.log"
run_rc=0
run_arm() {
  arm=$1; route=$2; dir="$OUT/$arm"; mkdir -p "$dir"
  if [ "$route" = off ]; then export MLX_QMV_NO_WIDE=1; else unset MLX_QMV_NO_WIDE; fi
  export R70_BINARY_SOURCE="R454_G5C_$arm" R70_ENGINE_CHANGE="R454_G5C_RIG_ON_ROUTE_$route"
  printf 'R454_G5C_ARM_START arm=%s route=%s bound_s=180 wheel_md5=%s\n' "$arm" "$route" "$ACTUAL_WHEEL" | tee -a "$OUT/session.log"
  timeout 180 "$PY" "$PROBE" phi4-mini "$MODEL" "$dir" unprofiled >"$dir/log" 2>&1
  rc=$?
  json="$dir/phi4-mini-unprofiled.json"
  if [ -f "$json" ]; then
    python3 - "$json" "$PINS" >>"$OUT/session.log" 2>&1 <<'PY'
import json,sys
d=json.load(open(sys.argv[1])); p=json.load(open(sys.argv[2]))['phi4-mini']['pr']; out=d.get('output_gate',{})
checks={'stream_8':out.get('stream_sha')==p['stream_8'],'logits_sha256':out.get('logits_sha256')==p['logits_sha256'],'tokens_8':out.get('generated_token_ids')==p['tokens_8']}
print('R454_G5C_COMPARE checks=%s actual_stream=%s expected_stream=%s actual_logits=%s expected_logits=%s' % (checks,out.get('stream_sha'),p['stream_8'],out.get('logits_sha256'),p['logits_sha256']))
sys.exit(0 if all(checks.values()) else 2)
PY
    if [ "$?" -ne 0 ]; then rc=2; fi
  else
    rc=1
  fi
  files=$(find "$dir" -maxdepth 1 -type f -name '*.json' | wc -l)
  printf 'R454_G5C_ARM_DONE arm=%s rc=%s result_files=%s wheel_md5=%s\n' "$arm" "$rc" "$files" "$ACTUAL_WHEEL" | tee -a "$OUT/session.log"
  if [ "$rc" -ne 0 ] || [ "$files" -ne 1 ]; then run_rc=1; return 1; fi
  return 0
}
run_arm route-off off || true
if [ "$run_rc" -eq 0 ]; then run_arm route-on on || true; fi
elapsed=$(( $(date +%s)-START_EPOCH ))
result_files=$(find "$OUT" -type f -name '*.json' | wc -l)
printf 'R454_G5C_DONE iso=%s elapsed_s=%s rc=%s result_files=%s expected_result_files=2\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$elapsed" "$run_rc" "$result_files" | tee -a "$OUT/session.log"
exit "$run_rc"
