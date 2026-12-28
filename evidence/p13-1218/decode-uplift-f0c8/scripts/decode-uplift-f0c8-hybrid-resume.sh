#!/bin/bash
set -u -o pipefail
BASE=/var/tmp/decode-uplift-f0c8
OUT=$BASE/hybrid-final
PROBE=/var/tmp/r454-tools/r454_g6b_probe.py
PY=<HOME>/.venvs/mlx-rocm-p13/bin/python
TREE=$BASE/tree-final
SITE=<HOME>/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
MD5=23c5d178d906c00925044208dc6e97d0
if [ ! -f "$PROBE" ] || [ ! -x "$PY" ]; then echo 'HYBRID_RESUME_ABORT missing probe or python'; exit 6; fi
mkdir -p "$OUT"
exec 9>>/var/tmp/gpu.lock.1
if ! flock -n 9; then echo 'HYBRID_RESUME_ABORT gpu lock held'; exit 4; fi
printf '%s\n' decode-uplift-f0c8-hybrid-resume >&9
ulimit -c 0
export HOME=<HOME> TMPDIR=/var/tmp XDG_CACHE_HOME=/var/tmp/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export ROCR_VISIBLE_DEVICES=0 TRANSFORMERS_NO_ADVISORY_WARNINGS=1
export MLX_ROCM_PREFILL_CACHE_RELEASE=0 MLX_GDN_FUSE_MODEL=1
export MLX_ROCM_F32_LOGITS=1 MLX_ROCM_LAST_POS_DEBUG=1
export R70_REPS=2 R70_OUTPUT_GATE=1 R70_REQUIRE_RESIDENCY=0 R446_DECODE=0
export R70_GEN_TOKENS=512 R454_BUILD_FINGERPRINT="$MD5"
unset MLX_QMV_NO_WIDE MLX_ROCM_LAST_POS_LOGITS MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES MLX_ROCM_QMM_DEQUANT_CACHE_SIZE MLX_ROCM_QMM_PATH_TRACE MLX_ROCM_DEQUANT_F32_PIN
printf 'HYBRID_RESUME_START iso=%s probe_md5=%s wheel_md5=%s target_processes_per_arm=5\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(md5sum "$PROBE" | cut -d' ' -f1)" "$MD5" >>"$OUT/session.log"
export PYTHONPATH="$TREE/python:/var/tmp/r446-python:$SITE"
export R70_REPO="$TREE" R70_EXPECTED_SO_MD5="$MD5"
run_arm() {
  face=$1; model=$2; arm=$3; rep=$4
  dir="$OUT/$face/$arm/rep$rep"
  result="$dir/$face-$arm.json"
  if [ -f "$result" ] && jq -e '.valid == true and .complete == true' "$result" >/dev/null 2>&1; then
    printf 'HYBRID_RESUME_ARM_SKIP iso=%s face=%s arm=%s rep=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$face" "$arm" "$rep" >>"$OUT/session.log"
    return 0
  fi
  mkdir -p "$dir"
  export R454_G6B_RUN_ID="$face-$arm-rep$rep" R70_BINARY_SOURCE="DECODE_UPLIFT_F0C8_HYBRID_RESUME_${face}_${arm}_rep${rep}" R70_ENGINE_CHANGE="HYBRID_FINAL_$arm"
  printf 'HYBRID_RESUME_ARM_START iso=%s run=%s face=%s arm=%s rep=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$R454_G6B_RUN_ID" "$face" "$arm" "$rep" >>"$OUT/session.log"
  timeout 300 "$PY" "$PROBE" "$face" "$model" "$dir" "$arm" >"$dir/log" 2>&1
  rc=$?
  printf 'HYBRID_RESUME_ARM_DONE iso=%s run=%s rc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$R454_G6B_RUN_ID" "$rc" >>"$OUT/session.log"
  return 0
}
for face in phi4-mini gemma-4-e4b; do
  if [ "$face" = phi4-mini ]; then model=<HOME>/models/Phi-4-mini-instruct-q8full; else model=<HOME>/models/gemma-4-e4b-it-4bit; fi
  for rep in 2 3 4; do
    if [ $((rep % 2)) -eq 0 ]; then arms='hybrid full-off'; else arms='full-off hybrid'; fi
    for arm in $arms; do run_arm "$face" "$model" "$arm" "$rep"; done
  done
done
printf 'HYBRID_RESUME_DONE iso=%s result_files=%s expected=20\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(find "$OUT" -type f -name '*.json' | wc -l)" >>"$OUT/session.log"
cat "$OUT/session.log"
