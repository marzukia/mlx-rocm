#!/bin/bash
# R453c round-2 GATE 2: timing (only if Gate 1 bit-exact).
# Board protocol: 3 rotated pairs x 5 steady reps (6 reps, cold excluded),
# one arm per process, per-run result files named by run.
#   board arm     = F32_LOGITS=1 PACKED_WORD_OUTPUT=0 (untouched wrapper-on)
#   candidate arm = F32_LOGITS=1 PACKED_WORD_OUTPUT=1 (packed wide read)
# The driver prints the per-run output digest and verdict into the run log;
# every run stamps the library md5 and build fingerprint (the probe's
# R70-ENV / R70-ARM-DONE lines). Session bound 3000 s.
set -u
OUT=${G2_OUT:-/var/tmp/r453c-4645/gate2}
PROBE=${G2_PROBE:-/var/tmp/r453c-4645/tools/r452_decode_probe.py}
PY=${G2_PY:-/var/tmp/r453c-4645/venv/bin/python}
REPO=${G2_REPO:-/var/tmp/r453c-4645/tree}
DEP=/var/tmp/r446-python
WHEEL=${G2_WHEEL:?G2_WHEEL required}
PHI4=/home/andryo/models/Phi-4-mini-instruct-q8full
MISTRAL=/home/andryo/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5
SESSION_BOUND=${G2_SESSION_BOUND:-3000}
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo 'G2-ABORT output exists'; exit 2; fi
mkdir -p "$OUT"
exec 9>>/var/tmp/gpu.lock.1
if ! flock -n 9; then echo 'G2-ABORT gpu lock held'; exit 4; fi
printf '%s\n' 'r453c-round2-gate2' >&9
ulimit -c 0
export TMPDIR=/var/tmp XDG_CACHE_HOME=/var/tmp/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
export MLX_ROCM_PREFILL_CACHE_RELEASE=0 MLX_GDN_FUSE_MODEL=1
export R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$WHEEL" R70_BINARY_SOURCE=R453C_G2 R70_ENGINE_CHANGE=R453C_PACKED_WIDE
export R70_REPS=6 R70_OUTPUT_GATE=1 R70_REQUIRE_RESIDENCY=0 R446_DECODE=1
export PYTHONPATH="$REPO/python:$DEP:/var/tmp/r453c-4645/venv/lib/python3.14/site-packages"
: >"$OUT/session.log"
START_EPOCH=$(date +%s)
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
printf 'G2_START iso=%s wheel_md5=%s probe_md5=%s faces=2 pairs=3 reps=6 cold_excluded=1 gen_phi4=512 gen_mistral=300 session_bound=%s\n' \
  "$START_ISO" "$WHEEL" "$(md5sum "$PROBE" | cut -d' ' -f1)" "$SESSION_BOUND" | tee -a "$OUT/session.log"
run_arm() {
  face=$1; model=$2; pair=$3; arm=$4; gen=$5
  dir="$OUT/$face/pair$pair-$arm"
  mkdir -p "$dir"
  now=$(date +%s); elapsed=$((now-START_EPOCH)); remaining=$((SESSION_BOUND-elapsed))
  if [ "$remaining" -lt 1 ]; then printf 'G2-ABORT session bound face=%s pair=%s arm=%s elapsed_s=%s\n' "$face" "$pair" "$arm" "$elapsed" | tee -a "$OUT/session.log"; exit 1; fi
  bound=300
  if [ "$remaining" -lt "$bound" ]; then bound=$remaining; fi
  if [ "$arm" = candidate ]; then export MLX_ROCM_PACKED_WORD_OUTPUT=1; else export MLX_ROCM_PACKED_WORD_OUTPUT=0; fi
  export MLX_ROCM_F32_LOGITS=1 R70_GEN_TOKENS="$gen"
  printf 'G2_ARM_START face=%s pair=%s arm=%s packed_word_output=%s generation_tokens=%s decode_tokens=%s bound_s=%s wheel_md5=%s\n' \
    "$face" "$pair" "$arm" "$MLX_ROCM_PACKED_WORD_OUTPUT" "$gen" "$((gen-1))" "$bound" "$WHEEL" | tee -a "$OUT/session.log"
  timeout "$bound" "$PY" "$PROBE" "$face" "$model" "$dir" unprofiled >"$dir/probe.log" 2>&1
  rc=$?
  files=$(find "$dir" -maxdepth 1 -type f -name '*.json' | wc -l)
  printf 'G2_ARM_DONE face=%s pair=%s arm=%s rc=%s result_files=%s\n' "$face" "$pair" "$arm" "$rc" "$files" | tee -a "$OUT/session.log"
  # per-run output digest + verdict into the run log
  if [ "$rc" -eq 0 ] && [ "$files" -eq 1 ]; then
    grep -a "^R70-OUTPUT " "$dir/probe.log" | head -1 | tee -a "$OUT/session.log"
    grep -a "^R70-ENV " "$dir/probe.log" | head -1 | tee -a "$OUT/session.log"
  else
    printf 'G2-RUN-VERDICT face=%s pair=%s arm=%s VERDICT=RUN-FAIL rc=%s\n' "$face" "$pair" "$arm" "$rc" | tee -a "$OUT/session.log"
  fi
  return 0
}
run_rc=0
for face in phi4-mini mistral-7b; do
  if [ "$face" = phi4-mini ]; then model=$PHI4; gen=512; else model=$MISTRAL; gen=300; fi
  for pair in 0 1 2; do
    if [ $((pair % 2)) -eq 0 ]; then first=board; second=candidate; else first=candidate; second=board; fi
    run_arm "$face" "$model" "$pair" "$first" "$gen" || { run_rc=1; break; }
    run_arm "$face" "$model" "$pair" "$second" "$gen" || { run_rc=1; break; }
  done
  [ "$run_rc" -ne 0 ] && break
done
elapsed=$(( $(date +%s) - START_EPOCH ))
result_files=$(find "$OUT" -type f -name '*.json' | wc -l)
printf 'G2_DONE iso=%s elapsed_s=%s rc=%s result_files=%s expected_result_files=12\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$elapsed" "$run_rc" "$result_files" | tee -a "$OUT/session.log"
exit "$run_rc"
