#!/bin/bash
set -u
OUT=${R454_G1_OUT:-<OUT_ATTEMPT1>}
TOOLS=${R454_G1_TOOLS:-<TOOLS>}
PROBE="$TOOLS/r452_decode_probe.py"
PY=$HOME/.venvs/mlx-rocm-p13/bin/python
SITE=$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
REPO=<REPO>
WHEEL=7561f76800808802b65e8e639e4d7b42
PHI4=$HOME/models/Phi-4-mini-instruct-q8full
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo 'R454-G1-ABORT output exists'; exit 2; fi
mkdir -p "$OUT"
exec 9>><VAR_TMP>/gpu.lock.1
if ! flock -n 9; then echo 'R454-G1-ABORT gpu lock held'; exit 4; fi
printf '%s\n' 'r454-g1-route-discriminator' >&9
ulimit -c 0
export HOME TMPDIR=<VAR_TMP> XDG_CACHE_HOME=<VAR_TMP>/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
export MLX_ROCM_PREFILL_CACHE_RELEASE=0 MLX_GDN_FUSE_MODEL=1 MLX_ROCM_PACKED_WORD_OUTPUT=0 MLX_ROCM_F32_LOGITS=0
export R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$WHEEL" R70_BINARY_SOURCE=${R454_G1_SOURCE:-R454_G1} R70_ENGINE_CHANGE=R454_G1_ROUTE_DISCRIMINATOR
export R70_REPS=6 R70_GEN_TOKENS=32 R70_OUTPUT_GATE=1 R70_REQUIRE_RESIDENCY=1 R446_DECODE=1
export PYTHONPATH="$REPO/python:<DEP>:$SITE"
ACTUAL_HEAD=$(git -C "$REPO" rev-parse HEAD)
ACTUAL_WHEEL=$(md5sum "$REPO/python/mlx/lib/libmlx.so" | cut -d' ' -f1)
if [ "$ACTUAL_HEAD" != 5708a0027ab31b2afe987d608d0153f8447451f5 ] || [ "$ACTUAL_WHEEL" != "$WHEEL" ]; then printf 'R454-G1-ABORT provenance head=%s wheel=%s\n' "$ACTUAL_HEAD" "$ACTUAL_WHEEL"; exit 5; fi
PROBE_MD5=$(md5sum "$PROBE" | cut -d' ' -f1)
: >"$OUT/session.log"
START_EPOCH=$(date +%s)
printf 'R454_G1_START iso=%s source_head=%s wheel_md5=%s probe_md5=%s optout_env=MLX_QMV_NO_WIDE arms=2 reps=6 cold_excluded=1 steady_per_arm=5 generation_tokens=32\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$ACTUAL_HEAD" "$ACTUAL_WHEEL" "$PROBE_MD5" | tee -a "$OUT/session.log"
run_arm() {
  arm=$1
  dir="$OUT/$arm"
  mkdir -p "$dir"
  if [ "$arm" = optout ]; then export MLX_QMV_NO_WIDE=1; else unset MLX_QMV_NO_WIDE; fi
  printf 'R454_G1_ARM_START arm=%s optout=%s bound_s=120 wheel_md5=%s\n' "$arm" "${MLX_QMV_NO_WIDE-unset}" "$ACTUAL_WHEEL" | tee -a "$OUT/session.log"
  timeout 120 "$PY" "$PROBE" phi4-mini "$PHI4" "$dir" unprofiled >"$dir/log" 2>&1
  rc=$?
  files=$(find "$dir" -maxdepth 1 -type f -name '*.json' | wc -l)
  printf 'R454_G1_ARM_DONE arm=%s rc=%s result_files=%s\n' "$arm" "$rc" "$files" | tee -a "$OUT/session.log"
  if [ "$rc" -ne 0 ] || [ "$files" -ne 1 ]; then return 1; fi
  return 0
}
run_rc=0
run_arm control || run_rc=1
if [ "$run_rc" -eq 0 ]; then run_arm optout || run_rc=1; fi
elapsed=$(( $(date +%s)-START_EPOCH ))
result_files=$(find "$OUT" -type f -name '*.json' | wc -l)
printf 'R454_G1_DONE iso=%s elapsed_s=%s rc=%s result_files=%s expected_result_files=2\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$elapsed" "$run_rc" "$result_files" | tee -a "$OUT/session.log"
exit "$run_rc"
