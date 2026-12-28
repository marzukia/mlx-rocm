#!/bin/bash
set -u -o pipefail
BASE=/var/tmp/decode-uplift-f0c8
OUT=$BASE/gate0b-final
PROBE=/var/tmp/r453c-floor/r452_decode_probe_gate0b.py
PY=<HOME>/.venvs/mlx-rocm-p13/bin/python
TREE=$BASE/tree-final
SITE=<HOME>/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
MD5=23c5d178d906c00925044208dc6e97d0
if [ ! -f "$PROBE" ] || [ ! -x "$PY" ]; then echo 'GATE0B_ABORT missing probe or python'; exit 6; fi
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo 'GATE0B_ABORT output exists'; exit 2; fi
mkdir -p "$OUT"
exec 9>>/var/tmp/gpu.lock.1
if ! flock -n 9; then echo 'GATE0B_ABORT gpu lock held'; exit 4; fi
printf '%s\n' decode-uplift-f0c8-gate0b >&9
ulimit -c 0
export HOME=<HOME> TMPDIR=/var/tmp XDG_CACHE_HOME=/var/tmp/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export ROCR_VISIBLE_DEVICES=0 TRANSFORMERS_NO_ADVISORY_WARNINGS=1
export MLX_ROCM_PREFILL_CACHE_RELEASE=0 MLX_GDN_FUSE_MODEL=1
export MLX_ROCM_F32_LOGITS=0 MLX_ROCM_PACKED_WORD_OUTPUT=0
export R70_REPS=6 R70_OUTPUT_GATE=1 R70_REQUIRE_RESIDENCY=0 R446_DECODE=1
export R70_GEN_TOKENS=512 R140_PROMPT_JSON=/var/tmp/r453c-floor/prompts/phi4-mini.json
unset MLX_QMV_NO_WIDE MLX_ROCM_LAST_POS_LOGITS MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES MLX_ROCM_QMM_DEQUANT_CACHE_SIZE MLX_ROCM_QMM_PATH_TRACE MLX_ROCM_DEQUANT_F32_PIN
: >"$OUT/session.log"
printf 'GATE0B_START iso=%s probe_md5=%s wheel_md5=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(md5sum "$PROBE" | cut -d' ' -f1)" "$MD5" >>"$OUT/session.log"
run_arm() {
  arm=$1
  dir="$OUT/$arm"
  mkdir -p "$dir"
  export PYTHONPATH="$TREE/python:/var/tmp/r446-python:$SITE"
  export R70_REPO="$TREE" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE="GATE0B_FINAL_$arm"
  if [ "$arm" = optout ]; then export MLX_QMV_NO_WIDE=1; else unset MLX_QMV_NO_WIDE; fi
  printf 'GATE0B_ARM_START iso=%s arm=%s no_wide=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$arm" "${MLX_QMV_NO_WIDE:-absent}" >>"$OUT/session.log"
  timeout 300 "$PY" "$PROBE" phi4-mini <HOME>/models/Phi-4-mini-instruct-q8full "$dir" unprofiled >"$dir/probe.log" 2>&1
  rc=$?
  printf 'GATE0B_ARM_DONE iso=%s arm=%s rc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$arm" "$rc" >>"$OUT/session.log"
  if [ "$rc" -ne 0 ]; then exit "$rc"; fi
}
run_arm untreated
run_arm optout
printf 'GATE0B_DONE iso=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >>"$OUT/session.log"
cat "$OUT/session.log"
