#!/bin/bash
# R4960 llama32-only correction A/B. The reference probe and wrapper supply
# the frozen 1021-token prompt; only MLX_ROCM_PACKED_WORD_OUTPUT changes.
set -u
TREE=${TREE:-/var/tmp/r4960-correction}
OUT=${OUT:-/var/tmp/r4960-llama32}
SO_MD5=${SO_MD5:-8f1f22252fe18a7e2eb4ee9416dc5497}
MODEL=/home/andryo/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e
PROBE=$TREE/evidence/p13-1218/r244-region-paired-board/scripts/r115_probe.py
WRAPPER=$TREE/evidence/p13-1218/r244-region-paired-board/scripts/prompt_override_runner.py
PROMPT=$TREE/.r4960/llama32-prompt.json
mkdir -p "$OUT"
exec 9>/var/tmp/gpu.lock.1
if ! flock -n 9; then echo "R4960-ABORT gpu lock held" | tee -a "$OUT/driver.log"; exit 4; fi
export HOME=/home/andryo TMPDIR=/var/tmp XDG_CACHE_HOME=/var/tmp/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
export MLX_ROCM_QMM_PATH_TRACE=1 MLX_ROCM_LAYOUT_FUSED_STAGING=1 MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES=2147483648
unset MLX_QMV_NO_WIDE MLX_ROCM_LAST_POS_LOGITS MLX_ROCM_LAST_POS_DEBUG MLX_ROCM_QMM_DEQUANT_GEMM MLX_ROCM_QMM_DEQUANT_M_THRESHOLD MLX_ROCM_WMMA_QMM MLX_ROCM_QMM_FUSED_UNPACK MLX_ROCM_QMM_ROW_REUSE MLX_ROCM_QMM_FP8 MLX_ROCM_QMM_FP8_BF16 MLX_ROCM_QMM_FP8_F16 MLX_QMV_IDOT MLX_ROCM_DEQUANT_F32_PIN MLX_ROCM_QMM_DEQUANT_CACHE_SIZE MLX_ROCM_FORCE_LOW_CU MLX_ROCM_FORCE_WARP_SIZE MLX_ROCM_PREFILL_CACHE_RELEASE MLX_GDN_FUSE_MODEL MLX_ROCM_F32_LOGITS MLX_ROCM_DECODE_SMALL_N MLX_ROCM_PACKED_WORD_OUTPUT
for i in 0 1 2 3 4; do
  round=$((i + 1))
  case $i in
    0|2|4) order="packed unpacked" ;;
    *) order="unpacked packed" ;;
  esac
  for arm in $order; do
    case $arm in
      packed) TOGGLE=1; PYV=/home/andryo/.venvs/mlx-rocm-r4956-packed/bin/python ;;
      unpacked) TOGGLE=0; PYV=/home/andryo/.venvs/mlx-rocm-r4956-unpacked/bin/python ;;
    esac
    D=$OUT/${arm}-r${round}
    mkdir -p "$D"
    echo "R4960-ARM arm=$arm toggle=$TOGGLE round=$round $(date -u)" | tee -a "$OUT/driver.log"
    R70_REPO=$TREE R70_EXPECTED_SO_MD5=$SO_MD5 R70_BINARY_SOURCE=R4960-$arm R70_REPS=10 R70_OUTPUT_GATE=1 R70_REQUIRE_RESIDENCY=0 R40R_PROBE_PATH=$PROBE R140_PROMPT_JSON=$PROMPT R141_PROMPT_JSON=$PROMPT R115_TIMER_ARM=1 MLX_ROCM_PACKED_WORD_OUTPUT=$TOGGLE \
      timeout 600 "$PYV" "$WRAPPER" llama32-3b "$MODEL" "$D" unprofiled > "$D/probe.log" 2>&1
    rc=$?
    echo "R4960-WA arm=$arm toggle=$TOGGLE round=$round rc=$rc $(date -u)" | tee -a "$OUT/driver.log"
  done
done
echo "R4960-DONE $(date -u)" | tee -a "$OUT/driver.log"
