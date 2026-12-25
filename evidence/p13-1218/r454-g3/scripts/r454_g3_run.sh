#!/bin/bash
set -u
OUT=${R454_G3_OUT:-<OUT_G3>}
TOOLS=${R454_G3_TOOLS:-<TOOLS>}
PROBE="$TOOLS/r449_decode_probe.dry.py"
PY=$HOME/.venvs/mlx-rocm-p13/bin/python
SITE=$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
REPO=<REPO>
WHEEL=7561f76800808802b65e8e639e4d7b42
PROMPT=$REPO/harness/battery/identity_prompt.txt
SESSION_BOUND=${R454_G3_SESSION_BOUND:-300}
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo 'R454-G3-ABORT output exists'; exit 2; fi
mkdir -p "$OUT"
exec 9>><VAR_TMP>/gpu.lock.1
if ! flock -n 9; then echo 'R454-G3-ABORT gpu lock held'; exit 4; fi
printf '%s\n' 'r454-g3-launch-count' >&9
ulimit -c 0
export HOME TMPDIR=<VAR_TMP> XDG_CACHE_HOME=<VAR_TMP>/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
export PYTHONPATH="$REPO/python:<DEP>:$SITE"
export R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$WHEEL" R70_BINARY_SOURCE=${R454_G3_SOURCE:-R454_G3} R70_ENGINE_CHANGE=NONE R70_OUTPUT_GATE=0 R70_REQUIRE_RESIDENCY=1
export MLX_PURE_DEBUG=1 MLX_ROCM_PREFILL_CACHE_RELEASE=0 MLX_GDN_FUSE_MODEL=1
export R449_REPO="$REPO" R449_STEPS=30 R449_DOT_STEPS=5 R449_REP=0
ACTUAL_HEAD=$(git -C "$REPO" rev-parse HEAD)
ACTUAL_WHEEL=$(md5sum "$REPO/python/mlx/lib/libmlx.so" | cut -d' ' -f1)
if [ "$ACTUAL_HEAD" != 5708a0027ab31b2afe987d608d0153f8447451f5 ] || [ "$ACTUAL_WHEEL" != "$WHEEL" ]; then printf 'R454-G3-ABORT provenance head=%s wheel=%s\n' "$ACTUAL_HEAD" "$ACTUAL_WHEEL"; exit 5; fi
PROBE_MD5=$(md5sum "$PROBE" | cut -d' ' -f1)
: >"$OUT/session.log"
START_EPOCH=$(date +%s)
printf 'R454_G3_START iso=%s source_head=%s wheel_md5=%s probe_md5=%s faces=2 reps_per_face=1 steps=30 dot_steps=5 session_bound=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$ACTUAL_HEAD" "$ACTUAL_WHEEL" "$PROBE_MD5" "$SESSION_BOUND" | tee -a "$OUT/session.log"
run_rc=0
run_face() {
  face=$1
  model=$2
  dir="$OUT/$face"; mkdir -p "$dir"
  now=$(date +%s); elapsed=$((now-START_EPOCH)); remaining=$((SESSION_BOUND-elapsed))
  if [ "$remaining" -lt 1 ]; then printf 'R454_G3_ABORT session_bound face=%s elapsed_s=%s\n' "$face" "$elapsed" | tee -a "$OUT/session.log"; run_rc=1; return; fi
  bound=150
  if [ "$remaining" -lt "$bound" ]; then bound=$remaining; fi
  export R449_FACE="$face" R449_OUT="$dir"
  printf 'R454_G3_ARM_START face=%s bound_s=%s wheel_md5=%s\n' "$face" "$bound" "$ACTUAL_WHEEL" | tee -a "$OUT/session.log"
  timeout "$bound" "$PY" "$PROBE" "$model" "$PROMPT" >"$dir/log" 2>&1
  rc=$?
  json="$dir/$face-rep00.json"
  if [ -f "$json" ]; then files=1; else files=0; fi
  printf 'R454_G3_ARM_DONE face=%s rc=%s result_files=%s\n' "$face" "$rc" "$files" | tee -a "$OUT/session.log"
  if [ "$rc" -ne 0 ] || [ "$files" -ne 1 ]; then run_rc=1; fi
}
run_face phi4-mini "$HOME/models/Phi-4-mini-instruct-q8full"
run_face mistral-7b "$HOME/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5"
elapsed=$(( $(date +%s)-START_EPOCH ))
result_files=$(find "$OUT" -type f -name '*-rep00.json' | wc -l)
printf 'R454_G3_DONE iso=%s elapsed_s=%s rc=%s result_files=%s expected_result_files=2\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$elapsed" "$run_rc" "$result_files" | tee -a "$OUT/session.log"
exit "$run_rc"
