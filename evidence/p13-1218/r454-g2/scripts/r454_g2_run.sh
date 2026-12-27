#!/bin/bash
set -u
OUT=${R454_G2_OUT:-<OUT_G2>}
TOOLS=${R454_G2_TOOLS:-<TOOLS>}
PROBE="$TOOLS/r454_mtp_probe.py"
PY=$HOME/.venvs/mlx-rocm-p13/bin/python
SITE=$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
REPO=<REPO>
WHEEL=7561f76800808802b65e8e639e4d7b42
MODEL=$HOME/models/Qwen3.5-4B-4bit
SESSION_BOUND=${R454_G2_SESSION_BOUND:-600}
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo 'R454-G2-ABORT output exists'; exit 2; fi
mkdir -p "$OUT"
exec 9>><VAR_TMP>/gpu.lock.1
if ! flock -n 9; then echo 'R454-G2-ABORT gpu lock held'; exit 4; fi
printf '%s\n' 'r454-g2-mtp-legs' >&9
ulimit -c 0
export HOME TMPDIR=<VAR_TMP> XDG_CACHE_HOME=<VAR_TMP>/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
export MLX_ROCM_PREFILL_CACHE_RELEASE=0 MLX_GDN_FUSE_MODEL=1 MLX_ROCM_PACKED_WORD_OUTPUT=0 MLX_ROCM_F32_LOGITS=0
export R454_REPO="$REPO" R454_MODEL="$MODEL" R454_BINARY_SOURCE=${R454_G2_SOURCE:-R454_G2}
export PYTHONPATH="$REPO/python:<DEP>:$SITE"
unset MLX_ROCM_LAST_POS_LOGITS MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES MLX_ROCM_QMM_DEQUANT_CACHE_SIZE
ACTUAL_HEAD=$(git -C "$REPO" rev-parse HEAD)
ACTUAL_WHEEL=$(md5sum "$REPO/python/mlx/lib/libmlx.so" | cut -d' ' -f1)
if [ "$ACTUAL_HEAD" != 5708a0027ab31b2afe987d608d0153f8447451f5 ] || [ "$ACTUAL_WHEEL" != "$WHEEL" ]; then printf 'R454-G2-ABORT provenance head=%s wheel=%s\n' "$ACTUAL_HEAD" "$ACTUAL_WHEEL"; exit 5; fi
PROBE_MD5=$(md5sum "$PROBE" | cut -d' ' -f1)
: >"$OUT/session.log"
START_EPOCH=$(date +%s)
printf 'R454_G2_START iso=%s source_head=%s wheel_md5=%s probe_md5=%s legs=3 reps_per_leg=3 generation_window=256 session_bound=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$ACTUAL_HEAD" "$ACTUAL_WHEEL" "$PROBE_MD5" "$SESSION_BOUND" | tee -a "$OUT/session.log"
run_rc=0
for k in 1 2 3; do
  now=$(date +%s); elapsed=$((now-START_EPOCH)); remaining=$((SESSION_BOUND-elapsed))
  if [ "$remaining" -lt 1 ]; then printf 'R454_G2_ABORT session_bound elapsed_s=%s\n' "$elapsed" | tee -a "$OUT/session.log"; run_rc=1; break; fi
  bound=180
  if [ "$remaining" -lt "$bound" ]; then bound=$remaining; fi
  dir="$OUT/k$k"; mkdir -p "$dir"
  printf 'R454_G2_ARM_START k=%s bound_s=%s wheel_md5=%s\n' "$k" "$bound" "$ACTUAL_WHEEL" | tee -a "$OUT/session.log"
  timeout "$bound" "$PY" "$PROBE" "$k" "$dir" >"$dir/log" 2>&1
  rc=$?
  files=$(find "$dir" -maxdepth 1 -type f -name 'result.json' | wc -l)
  printf 'R454_G2_ARM_DONE k=%s rc=%s result_files=%s\n' "$k" "$rc" "$files" | tee -a "$OUT/session.log"
  if [ "$rc" -ne 0 ] || [ "$files" -ne 1 ]; then run_rc=1; break; fi
done
elapsed=$(( $(date +%s)-START_EPOCH ))
result_files=$(find "$OUT" -type f -name 'result.json' | wc -l)
printf 'R454_G2_DONE iso=%s elapsed_s=%s rc=%s result_files=%s expected_result_files=3\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$elapsed" "$run_rc" "$result_files" | tee -a "$OUT/session.log"
exit "$run_rc"
