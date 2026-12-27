#!/bin/bash
set -u
OUT=/var/tmp/r449-output
TOOLS=/var/tmp/r449-tools
PROBE=$TOOLS/r449_decode_probe.py
PY=<HOME>/.venvs/mlx-rocm-p13/bin/python
REPO=/var/tmp/r446-main
DEP=/var/tmp/r446-python
SITE=<HOME>/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
PROMPT=$REPO/harness/battery/identity_prompt.txt
EXPECTED_HEAD=5708a0027ab31b2afe987d608d0153f8447451f5
EXPECTED_WHEEL=7561f76800808802b65e8e639e4d7b42
REPS=${R449_REPS:-5}
SESSION_BOUND=${R449_SESSION_BOUND:-600}
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo 'R449-ABORT output exists'; exit 2; fi
mkdir -p "$OUT"
exec 9>>/var/tmp/gpu.lock.1
if ! flock -n 9; then echo 'R449-ABORT gpu lock held'; exit 4; fi
printf '%s\n' 'r449-decode-partition' >&9
ulimit -c 0
export HOME=<HOME> TMPDIR=/var/tmp XDG_CACHE_HOME=/var/tmp/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
export PYTHONPATH="$REPO/python:$DEP:$SITE"
export R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$EXPECTED_WHEEL" R70_BINARY_SOURCE=R449 R70_ENGINE_CHANGE=NONE R70_OUTPUT_GATE=0 R70_REQUIRE_RESIDENCY=1
export MLX_PURE_DEBUG=1 MLX_ROCM_PREFILL_CACHE_RELEASE=0 MLX_GDN_FUSE_MODEL=1
export R449_REPO="$REPO" R449_STEPS=30 R449_DOT_STEPS=5
ACTUAL_HEAD=$(git -C "$REPO" rev-parse HEAD)
ACTUAL_WHEEL=$(md5sum "$REPO/python/mlx/lib/libmlx.so" | cut -d' ' -f1)
if [ "$ACTUAL_HEAD" != "$EXPECTED_HEAD" ] || [ "$ACTUAL_WHEEL" != "$EXPECTED_WHEEL" ]; then echo "R449-ABORT provenance head=$ACTUAL_HEAD wheel=$ACTUAL_WHEEL"; exit 5; fi
PROBE_MD5=$(md5sum "$PROBE" | cut -d' ' -f1)
: > "$OUT/SESSION.log"
START_EPOCH=$(date +%s)
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
printf 'R449_START iso=%s source_head=%s wheel_md5=%s probe_md5=%s faces=2 reps_per_face=%s steps_per_rep=30 session_bound=%s\n' "$START_ISO" "$ACTUAL_HEAD" "$ACTUAL_WHEEL" "$PROBE_MD5" "$REPS" "$SESSION_BOUND" | tee -a "$OUT/SESSION.log"
run_rc=0
run_face() {
  face=$1
  model=$2
  dir="$OUT/$face"
  mkdir -p "$dir"
  rep=0
  while [ "$rep" -lt "$REPS" ]; do
    now=$(date +%s); elapsed=$((now-START_EPOCH))
    if [ "$elapsed" -ge "$SESSION_BOUND" ]; then printf 'R449-ABORT session bound face=%s elapsed_s=%s\n' "$face" "$elapsed" | tee -a "$OUT/SESSION.log"; run_rc=1; return; fi
    stamp=$(printf '%02d' "$rep")
    export R449_FACE="$face" R449_REP="$rep" R449_OUT="$dir"
    log="$dir/rep$stamp.log"
    timeout 120 "$PY" "$PROBE" "$model" "$PROMPT" >"$log" 2>&1
    rc=$?
    json="$dir/$face-rep$stamp.json"
    if [ -f "$json" ]; then files=1; else files=0; fi
    printf 'R449_ARM_DONE face=%s rep=%s rc=%s json=%s log=%s\n' "$face" "$rep" "$rc" "$files" "$log" | tee -a "$OUT/SESSION.log"
    if [ "$rc" -ne 0 ]; then run_rc=1; return; fi
    rep=$((rep+1))
  done
}
run_face phi4-mini <HOME>/models/Phi-4-mini-instruct-q8full
if [ "$run_rc" -eq 0 ]; then run_face mistral-7b <HOME>/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5; fi
elapsed=$(( $(date +%s)-START_EPOCH ))
total_files=$(find "$OUT" -type f -name '*-rep*.json' | wc -l)
printf 'R449_DONE iso=%s elapsed_s=%s rc=%s per_run_files=%s expected_per_run_files=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$elapsed" "$run_rc" "$total_files" "$((REPS*2))" | tee -a "$OUT/SESSION.log"
exit "$run_rc"
