#!/bin/bash
# R4946 clean matched Neon rerun driver (run 4937 rerun, operator
# 1587993619552407584, RULING-4805): window-A probe + seven-face decode
# battery + MTP speculative legs (k=1/2/3), five rounds per arm, arm
# order rotated (r1 base->cand, r2 cand->base, ...), the GPU lock held
# for the whole session. Clean build trees at record head 36a4f588
# (base: no edits; cand: single-file qmm.hip diff). Requested-n matches
# the loop: windowA 2 arms x 5 rounds x 7 faces = 70, battery 70, MTP
# 2 arms x 5 rounds x 3 k x 5 runs = 150.
# Regime: the frozen-pin banked-board env (trace + fused staging +
# dequant cache cap); the probe and battery pop the cache var themselves
# (the default-pin window-A regime, as the banked board ran).
set -u
R=/var/tmp/r4946
BASE_MD5=${BASE_MD5:?BASE_MD5 required}
CAND_MD5=${CAND_MD5:?CAND_MD5 required}
OUT=$R/out
mkdir -p "$OUT"
exec 9>/var/tmp/gpu.lock.1
if ! flock -n 9; then echo "R4946-ABORT gpu lock held at start" | tee -a "$OUT/driver.log"; exit 4; fi
export HOME=/home/andryo TMPDIR=/var/tmp XDG_CACHE_HOME=/var/tmp/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0 BOX_NAME=marzuki-neon
export MLX_ROCM_QMM_PATH_TRACE=1 MLX_ROCM_LAYOUT_FUSED_STAGING=1 MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES=2147483648
unset MLX_QMV_NO_WIDE MLX_ROCM_LAST_POS_LOGITS MLX_ROCM_LAST_POS_DEBUG MLX_ROCM_QMM_DEQUANT_GEMM MLX_ROCM_QMM_DEQUANT_M_THRESHOLD MLX_ROCM_WMMA_QMM MLX_ROCM_QMM_FUSED_UNPACK MLX_ROCM_QMM_ROW_REUSE MLX_ROCM_QMM_FP8 MLX_ROCM_QMM_FP8_BF16 MLX_ROCM_QMM_FP8_F16 MLX_QMV_IDOT MLX_ROCM_DEQUANT_F32_PIN MLX_ROCM_QMM_DEQUANT_CACHE_SIZE MLX_ROCM_FORCE_LOW_CU MLX_ROCM_FORCE_WARP_SIZE MLX_ROCM_PREFILL_CACHE_RELEASE MLX_GDN_FUSE_MODEL MLX_ROCM_F32_LOGITS MLX_ROCM_PACKED_WORD_OUTPUT MLX_ROCM_DECODE_SMALL_N
PROBE=/var/tmp/r242-repeat-control/scripts/r70_probe.py
MTP=$R/r4946_mtp_leg.py
MTP_SRC=/home/andryo/models/Qwen3.5-4B-4bit
FACES="llama32-3b:/home/andryo/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e
phi4-mini:/home/andryo/models/Phi-4-mini-instruct-q8full
mistral-7b:/home/andryo/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5
llama31-8b:/home/andryo/.cache/huggingface/hub/models--mlx-community--Llama-3.1-8B-Instruct-4bit/snapshots/90215b22ec18e72f623dde2ea7af4097025160e2
gemma-4-e4b:/home/andryo/models/gemma-4-e4b-it-4bit
qwen35-4b:/home/andryo/models/Qwen3.5-4B-4bit
nemotron-e4b:/home/andryo/models/Nemotron-3.5-Bolt-E4B-4bit"
echo "R4946-START $(date -u) regime=frozen-pin rounds=5 arms=base,cand base_tree=36a4f588 cand_tree=36a4f588+cand.patch base_md5=$BASE_MD5 cand_md5=$CAND_MD5" | tee -a "$OUT/driver.log"
for i in 0 1 2 3 4; do
  round=$((i + 1))
  case $i in
    0|2|4) order="base cand" ;;
    *) order="cand base" ;;
  esac
  for arm in $order; do
    case $arm in
      base) MD5=$BASE_MD5; REPO=$R-base; PYV=/home/andryo/.venvs/mlx-rocm-r4946-base/bin/python ;;
      cand) MD5=$CAND_MD5; REPO=$R-cand; PYV=/home/andryo/.venvs/mlx-rocm-r4946-cand/bin/python ;;
    esac
    echo "R4946-ARM arm=$arm round=$round phase=windowA $(date -u)" | tee -a "$OUT/driver.log"
    while IFS=: read -r face src; do
      D=$OUT/${arm}-r${round}-wa/$face
      mkdir -p "$D"
      R70_REPO=$REPO R70_EXPECTED_SO_MD5=$MD5 R70_BINARY_SOURCE=R4946-$arm R70_REPS=10 R70_OUTPUT_GATE=1 R70_REQUIRE_RESIDENCY=0 \
        timeout 600 "$PYV" "$PROBE" "$face" "$src" "$D" unprofiled > "$D/probe.log" 2>&1
      echo "R4946-WA arm=$arm round=$round face=$face rc=$? $(date -u)" | tee -a "$OUT/driver.log"
    done <<FACES_EOF
$FACES
FACES_EOF
    echo "R4946-ARM arm=$arm round=$round phase=battery $(date -u)" | tee -a "$OUT/driver.log"
    ARM=$arm EXPECTED_SO_MD5=$MD5 OUT=$OUT/${arm}-r${round}-bat ATTEMPT=$round \
      timeout 1500 bash "$R/r4946-runner-arm.sh" > "$OUT/${arm}-r${round}-bat-outer.log" 2>&1
    echo "R4946-BAT arm=$arm round=$round rc=$? $(date -u)" | tee -a "$OUT/driver.log"
    echo "R4946-ARM arm=$arm round=$round phase=mtp $(date -u)" | tee -a "$OUT/driver.log"
    for k in 1 2 3; do
      D=$OUT/${arm}-r${round}-mtp-k$k
      mkdir -p "$D"
      R4946_REPO=$REPO R4946_EXPECTED_SO_MD5=$MD5 R4946_MODEL_SRC=$MTP_SRC R4946_WARMUP_ONLY=1 \
        timeout 300 "$PYV" "$MTP" "$k" "$D/warmup" > "$D/warmup.log" 2>&1
      echo "R4946-MTP-WARMUP arm=$arm round=$round k=$k rc=$? $(date -u)" | tee -a "$OUT/driver.log"
      for j in 1 2 3 4 5; do
        mkdir -p "$D/run$j"
        R4946_REPO=$REPO R4946_EXPECTED_SO_MD5=$MD5 R4946_MODEL_SRC=$MTP_SRC \
          timeout 300 "$PYV" "$MTP" "$k" "$D/run$j" > "$D/run$j.log" 2>&1
        echo "R4946-MTP arm=$arm round=$round k=$k run=$j rc=$? $(date -u)" | tee -a "$OUT/driver.log"
      done
    done
  done
done
# count surviving results against the requested n (matches the loop:
# 2 arms x 5 rounds x 7 faces = 70; 2 arms x 5 rounds x 3 k x 5 runs = 150)
wa=$(find $OUT -path "*-wa/*" -name "*.json" | wc -l)
bat=$(find $OUT -path "*-bat/raw/*" -name "*.json" | wc -l)
mtp=$(find $OUT -path "*-mtp-*" -name "mtp-k*.json" | wc -l)
echo "R4946-COUNT windowA=$wa/70 battery=$bat/70 mtp=$mtp/150 $(date -u)" | tee -a "$OUT/driver.log"
echo "R4946-DONE $(date -u)" | tee -a "$OUT/driver.log"
python3 "$R/r4946_finalize.py" "$OUT" "$R/banked-board.json" > "$OUT/finalize.log" 2>&1
echo "R4946-FINALIZE rc=$? $(date -u)" | tee -a "$OUT/driver.log"
