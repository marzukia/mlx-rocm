#!/bin/bash
set -u
OUT=/var/tmp/r449-dry
TOOLS=/var/tmp/r449-tools
PROBE=$TOOLS/r449_decode_probe.dry.py
PY=<HOME>/.venvs/mlx-rocm-p13/bin/python
REPO=/var/tmp/r446-main
DEP=/var/tmp/r446-python
SITE=<HOME>/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
MODEL=<HOME>/models/Phi-4-mini-instruct-q8full
PROMPT=$REPO/harness/battery/identity_prompt.txt
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo 'R449-DRY-ABORT output exists'; exit 2; fi
mkdir -p "$OUT"
exec 9>>/var/tmp/gpu.lock.1
if ! flock -n 9; then echo 'R449-DRY-ABORT gpu lock held'; exit 4; fi
printf '%s\n' 'r449-dry-smoke' >&9
export HOME=<HOME> TMPDIR=/var/tmp XDG_CACHE_HOME=/var/tmp/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
export PYTHONPATH="$REPO/python:$DEP:$SITE"
export R70_REPO="$REPO" R70_EXPECTED_SO_MD5=7561f76800808802b65e8e639e4d7b42 R70_BINARY_SOURCE=R449_DRY R70_ENGINE_CHANGE=NONE R70_OUTPUT_GATE=0 R70_REQUIRE_RESIDENCY=1
export MLX_PURE_DEBUG=1 MLX_ROCM_PREFILL_CACHE_RELEASE=0 MLX_GDN_FUSE_MODEL=1
export R449_REPO="$REPO" R449_STEPS=1 R449_DOT_STEPS=1 R449_FACE=dry-smoke R449_REP=99 R449_OUT="$OUT"
printf 'R449-DRY-COMMAND %s %s %s %s\n' "$PY" "$PROBE" "$MODEL" "$PROMPT" | tee "$OUT/resolved-command.txt"
old_ifs=$IFS; IFS=:
for entry in $PYTHONPATH; do
  if [ -e "$entry" ]; then exists=yes; else exists=no; fi
  printf 'R449-DRY-PYTHONPATH entry=%s exists=%s\n' "$entry" "$exists" | tee -a "$OUT/resolved-command.txt"
done
IFS=$old_ifs
"$PY" -c 'import hashlib; from pathlib import Path; import mlx.core as mx; p=Path(mx.__file__).resolve().parent/"lib"/"libmlx.so"; print("R449-DRY-LOADED_LIBRARY path=%s md5=%s" % (p, hashlib.md5(p.read_bytes()).hexdigest()))' | tee -a "$OUT/resolved-command.txt"
start=$(date -u +%Y-%m-%dT%H:%M:%SZ); start_epoch=$(date +%s)
timeout 120 "$PY" "$PROBE" "$MODEL" "$PROMPT" >"$OUT/smoke.log" 2>&1
rc=$?
elapsed=$(( $(date +%s)-start_epoch ))
grep -a '\[cap\]' "$OUT/smoke.log" >"$OUT/capture-lines.txt" || true
capture_lines=$(wc -l <"$OUT/capture-lines.txt")
printf 'R449_DRY_DONE start=%s done=%s elapsed_s=%s rc=%s capture_lines=%s\n' "$start" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$elapsed" "$rc" "$capture_lines" | tee -a "$OUT/resolved-command.txt"
if [ "$capture_lines" -eq 0 ]; then exit 2; fi
exit 0
