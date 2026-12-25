#!/bin/bash
set -u
OUT=${R452_OUT:-/var/tmp/r452-output}
PROBE=/var/tmp/r452-tools/r452_decode_probe.py
PY=$HOME/.venvs/mlx-rocm-p13/bin/python
SITE=$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
REPO=/var/tmp/r446-main
WHEEL=7561f76800808802b65e8e639e4d7b42
PHI4=$HOME/models/Phi-4-mini-instruct-q8full
MISTRAL=$HOME/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5
SESSION_BOUND=${R452_SESSION_BOUND:-600}
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo 'R452-ABORT output exists'; exit 2; fi
mkdir -p "$OUT"
exec 9>>/var/tmp/gpu.lock.1
if ! flock -n 9; then echo 'R452-ABORT gpu lock held'; exit 4; fi
printf '%s\n' 'r452-board-protocol' >&9
ulimit -c 0
export HOME TMPDIR=/var/tmp XDG_CACHE_HOME=/var/tmp/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
export MLX_ROCM_PREFILL_CACHE_RELEASE=0 MLX_GDN_FUSE_MODEL=1 MLX_ROCM_PACKED_WORD_OUTPUT=0
export R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$WHEEL" R70_BINARY_SOURCE=R452a R70_ENGINE_CHANGE=R452A_BOARD
export R70_REPS=6 R70_OUTPUT_GATE=1 R70_REQUIRE_RESIDENCY=1 R446_DECODE=1
export PYTHONPATH="$REPO/python:/var/tmp/r446-python:$SITE"
: >"$OUT/session.log"
START_EPOCH=$(date +%s)
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
printf 'R452_START iso=%s wheel_md5=%s probe_md5=%s faces=2 pairs_per_face=3 reps_per_process=6 cold_excluded=1 generation_tokens_phi4=512 generation_tokens_mistral=300 decode_tokens_phi4=511 decode_tokens_mistral=299 session_bound=%s\n' "$START_ISO" "$WHEEL" "$(md5sum "$PROBE" | cut -d' ' -f1)" "$SESSION_BOUND" | tee -a "$OUT/session.log"
run_arm() {
  face=$1; model=$2; pair=$3; arm=$4; flag=$5
  dir="$OUT/$face/pair$pair/$arm"
  mkdir -p "$dir"
  now=$(date +%s); elapsed=$((now-START_EPOCH)); remaining=$((SESSION_BOUND-elapsed))
  if [ "$remaining" -lt 1 ]; then printf 'R452-ABORT session bound face=%s pair=%s arm=%s elapsed_s=%s\n' "$face" "$pair" "$arm" "$elapsed" | tee -a "$OUT/session.log"; return 1; fi
  bound=180
  if [ "$remaining" -lt "$bound" ]; then bound=$remaining; fi
  if [ "$face" = phi4-mini ]; then gen=512; else gen=300; fi
  export R70_GEN_TOKENS="$gen" MLX_ROCM_F32_LOGITS="$flag"
  printf 'R452_ARM_START face=%s pair=%s arm=%s override=%s generation_tokens=%s decode_tokens=%s bound_s=%s wheel_md5=%s\n' "$face" "$pair" "$arm" "$flag" "$gen" "$((gen-1))" "$bound" "$WHEEL" | tee -a "$OUT/session.log"
  timeout "$bound" "$PY" "$PROBE" "$face" "$model" "$dir" unprofiled >>"$OUT/session.log" 2>&1
  rc=$?
  files=$(find "$dir" -maxdepth 1 -type f -name '*.json' | wc -l)
  printf 'R452_ARM_DONE face=%s pair=%s arm=%s rc=%s result_files=%s\n' "$face" "$pair" "$arm" "$rc" "$files" | tee -a "$OUT/session.log"
  if [ "$rc" -ne 0 ] || [ "$files" -ne 1 ]; then return 1; fi
  summary="$dir/$face-unprofiled.json"
  current=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print("\n".join(sorted({r.get("stream_sha") for r in d["reps"]} | {d["output_gate"].get("stream_sha")})))' "$summary")
  ref="$OUT/$face.stream-ref"
  if [ -f "$ref" ]; then
    if [ "$current" != "$(<"$ref")" ]; then printf 'R452-GATE-FAIL stream_move face=%s pair=%s arm=%s\n' "$face" "$pair" "$arm" | tee -a "$OUT/session.log"; return 1; fi
  else
    printf '%s\n' "$current" >"$ref"
  fi
  return 0
}
run_rc=0
while IFS='|' read -r face model pair arm flag; do
  run_arm "$face" "$model" "$pair" "$arm" "$flag" || { run_rc=1; break; }
done <<SPECS
phi4-mini|$PHI4|0|off|0
phi4-mini|$PHI4|0|on|1
phi4-mini|$PHI4|1|on|1
phi4-mini|$PHI4|1|off|0
phi4-mini|$PHI4|2|off|0
phi4-mini|$PHI4|2|on|1
mistral-7b|$MISTRAL|0|on|1
mistral-7b|$MISTRAL|0|off|0
mistral-7b|$MISTRAL|1|off|0
mistral-7b|$MISTRAL|1|on|1
mistral-7b|$MISTRAL|2|on|1
mistral-7b|$MISTRAL|2|off|0
SPECS
elapsed=$(( $(date +%s)-START_EPOCH ))
result_files=$(find "$OUT" -type f -name '*.json' | wc -l)
printf 'R452_DONE iso=%s elapsed_s=%s rc=%s result_files=%s expected_result_files=12\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$elapsed" "$run_rc" "$result_files" | tee -a "$OUT/session.log"
exit "$run_rc"
