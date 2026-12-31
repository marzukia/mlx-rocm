#!/bin/bash
# R4946 smoke: per arm, window-A probe (llama32-3b, 3 reps), one battery
# face (llama32-3b, the shim tool), MTP warmup. Gated by the GPU lock.
set -u
export HOME=/home/andryo TMPDIR=/var/tmp XDG_CACHE_HOME=/var/tmp/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0 BOX_NAME=marzuki-neon
export MLX_ROCM_QMM_PATH_TRACE=1 MLX_ROCM_LAYOUT_FUSED_STAGING=1 MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES=2147483648
unset MLX_QMV_NO_WIDE MLX_ROCM_LAST_POS_LOGITS MLX_ROCM_LAST_POS_DEBUG MLX_ROCM_QMM_DEQUANT_GEMM MLX_ROCM_QMM_DEQUANT_M_THRESHOLD MLX_ROCM_WMMA_QMM MLX_ROCM_QMM_FUSED_UNPACK MLX_ROCM_QMM_ROW_REUSE MLX_ROCM_QMM_FP8 MLX_ROCM_QMM_FP8_BF16 MLX_ROCM_QMM_FP8_F16 MLX_QMV_IDOT MLX_ROCM_DEQUANT_F32_PIN MLX_ROCM_QMM_DEQUANT_CACHE_SIZE MLX_ROCM_FORCE_LOW_CU MLX_ROCM_FORCE_WARP_SIZE MLX_ROCM_PREFILL_CACHE_RELEASE MLX_GDN_FUSE_MODEL MLX_ROCM_F32_LOGITS MLX_ROCM_PACKED_WORD_OUTPUT MLX_ROCM_DECODE_SMALL_N
PROBE=/var/tmp/r242-repeat-control/scripts/r70_probe.py
MTP=/var/tmp/r4948/r4948_mtp_leg.py
MTP_SRC=/home/andryo/models/Qwen3.5-4B-4bit
R=/var/tmp/r4948
mkdir -p $R/tmp
exec 9>/var/tmp/gpu.lock.1
if ! flock -n 9; then echo "SMOKE-ABORT gpu lock held"; exit 4; fi
echo "SMOKE-START $(date -u)"
for arm in base cand; do
  V=/home/andryo/.venvs/mlx-rocm-r4948-$arm/bin/python
  T=/var/tmp/r4948-$arm
  case $arm in
    base) MD5=$BASE_MD5 ;;
    cand) MD5=$CAND_MD5 ;;
  esac
  D=$R/smoke/$arm
  mkdir -p $D
  echo "SMOKE arm=$arm phase=windowA $(date -u)"
  R70_REPO=$T R70_EXPECTED_SO_MD5=$MD5 R70_BINARY_SOURCE=R4948-$arm R70_REPS=3 R70_OUTPUT_GATE=1 R70_REQUIRE_RESIDENCY=0 \
    timeout 300 "$V" "$PROBE" "llama32-3b" "/home/andryo/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e" "$D/wa" unprofiled > "$D/wa.log" 2>&1
  echo "SMOKE arm=$arm wa rc=$? $(date -u)"
  echo "SMOKE arm=$arm phase=battery $(date -u)"
  env -u MLX_ROCM_DEQUANT_F32_PIN TMPDIR=$R/tmp \
    timeout 300 "$V" "$R/tool-$arm/evidence/p13-1218/decode_battery.py" "llama32-3b" "/home/andryo/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e" "$D/bat" > "$D/bat.log" 2>&1
  echo "SMOKE arm=$arm bat rc=$? $(date -u)"
  echo "SMOKE arm=$arm phase=mtp-warmup $(date -u)"
  R4948_REPO=$T R4948_EXPECTED_SO_MD5=$MD5 R4948_MODEL_SRC=$MTP_SRC R4948_WARMUP_ONLY=1 \
    timeout 300 "$V" "$MTP" "1" "$D/mtp" > "$D/mtp.log" 2>&1
  echo "SMOKE arm=$arm mtp rc=$? $(date -u)"
done
echo "SMOKE-DONE $(date -u)"
