#!/bin/bash
set -u
OUT=${R454_G5B_ACTIVITY_OUT:-<VAR_TMP>/r454-g5b-activity-output}
TOOLS=<TOOLS>
PROBE=$TOOLS/r452_decode_probe.py
PY=$HOME/.venvs/mlx-rocm-p13/bin/python
SITE=$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
REPO=<VAR_TMP>/r454-g5b-tree
DEP=<DEP>
WHEEL=ef04c7be047fa4be0ae8148d7ec4338d
MODEL=$HOME/models/Phi-4-mini-instruct-q8full
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo 'R454-G5B-ACTIVITY-ABORT output exists'; exit 2; fi
mkdir -p "$OUT"
exec 9>><VAR_TMP>/gpu.lock.1
if ! flock -n 9; then echo 'R454-G5B-ACTIVITY-ABORT gpu lock held'; exit 4; fi
printf '%s\n' 'r454-g5b-activity-proof' >&9
ulimit -c 0
export HOME TMPDIR=<VAR_TMP> XDG_CACHE_HOME=<VAR_TMP>/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
export MLX_ROCM_PREFILL_CACHE_RELEASE=0 MLX_GDN_FUSE_MODEL=1 MLX_ROCM_PACKED_WORD_OUTPUT=1 MLX_ROCM_F32_LOGITS=1 MLX_ROCM_LAST_POS_DEBUG=1 MLX_ROCM_QMM_PATH_TRACE=1
export R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$WHEEL" R70_BINARY_SOURCE=R454_G5B_ACTIVITY R70_ENGINE_CHANGE=R454_G5B_RECORD_PACKED
export R70_REPS=1 R70_GEN_TOKENS=8 R70_OUTPUT_GATE=0 R70_REQUIRE_RESIDENCY=0 R446_DECODE=1
export PYTHONPATH="$REPO/python:$DEP:$SITE"
unset MLX_ROCM_LAST_POS_LOGITS MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES MLX_ROCM_QMM_DEQUANT_CACHE_SIZE MLX_QMV_NO_WIDE
ACTUAL_HEAD=$(git -C "$REPO" rev-parse HEAD)
ACTUAL_WHEEL=$(md5sum "$REPO/python/mlx/lib/libmlx.so" | cut -d' ' -f1)
ACTUAL_HARNESS=$(md5sum "$REPO/harness/f32_logits.py" | cut -d' ' -f1)
if [ "$ACTUAL_HEAD" != 069c73830fd4f0934d30cd62e6b04948c85556e4 ] || [ "$ACTUAL_WHEEL" != "$WHEEL" ] || [ "$ACTUAL_HARNESS" != 80cda9160219d6d3a02b53aad8b9b230 ]; then printf 'R454-G5B-ACTIVITY-ABORT provenance head=%s wheel=%s harness=%s\n' "$ACTUAL_HEAD" "$ACTUAL_WHEEL" "$ACTUAL_HARNESS"; exit 5; fi
: >"$OUT/session.log"
START_EPOCH=$(date +%s)
printf 'R454_G5B_ACTIVITY_START iso=%s head=%s wheel_md5=%s harness_md5=%s probe_md5=%s packed_word_output=1 debug=1 reps=1 generation_tokens=8\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$ACTUAL_HEAD" "$ACTUAL_WHEEL" "$ACTUAL_HARNESS" "$(md5sum "$PROBE" | cut -d' ' -f1)" | tee -a "$OUT/session.log"
timeout 120 "$PY" "$PROBE" phi4-mini "$MODEL" "$OUT" unprofiled >"$OUT/log" 2>&1
rc=$?
if ! grep -q 'B-LPXDBG-CALL.*packed_word_output=1' "$OUT/log"; then echo 'R454_G5B_ACTIVITY_NULL missing packed debug line' | tee -a "$OUT/session.log"; rc=1; fi
files=$(find "$OUT" -maxdepth 1 -type f -name '*.json' | wc -l)
printf 'R454_G5B_ACTIVITY_ARM_DONE rc=%s result_files=%s wheel_md5=%s packed_debug_lines=%s x_f32_trace_lines=%s\n' "$rc" "$files" "$ACTUAL_WHEEL" "$(grep -c 'B-LPXDBG-CALL.*packed_word_output=1' "$OUT/log" || true)" "$(grep -c 'x=f32' "$OUT/log" || true)" | tee -a "$OUT/session.log"
elapsed=$(( $(date +%s)-START_EPOCH ))
printf 'R454_G5B_ACTIVITY_DONE iso=%s elapsed_s=%s rc=%s result_files=%s expected_result_files=1\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$elapsed" "$rc" "$files" | tee -a "$OUT/session.log"
if [ "$rc" -ne 0 ] || [ "$files" -ne 1 ]; then exit 1; fi
exit 0
