#!/bin/bash
set -u
A="${R102_ATTEMPT_DIR:-$HOME/r102-attempt1}"
PY="${R102_PYTHON:-$HOME/r62-attempt1/venv/bin/python}"
PROBE="${R102_PROBE:-$HOME/r87-attempt1/r70_probe.py}"
BASELINE_REPO="${R102_BASELINE_REPO:-$HOME/r72-packed-read-v2}"
SHIPPED_REPO="${R102_SHIPPED_REPO:-$HOME/r94-candidate}"
BASELINE_PYROOT="${R102_BASELINE_PYROOT:-$HOME/r72-attempt2/candidate-python}"
SHIPPED_PYROOT="${R102_SHIPPED_PYROOT:-$HOME/r102-venv/lib/python3.14/site-packages}"
BASELINE_MD5=6552c32444b5a7a4edced958511af1e9
SHIPPED_MD5=23039c8fa8777db8ec83763fef442fc0
BASELINE_HEAD=8f68671939cc51b19cc868ba5c9e446c1154cfc8
SHIPPED_HEAD=d4428f7d9473a36ad9015d6aa018ed0bcfb541ca
PHI4_MODEL="${R102_PHI4_MODEL:-$HOME/models/Phi-4-mini-instruct-q8full}"
GEMMA_MODEL="${R102_GEMMA_MODEL:-$HOME/models/gemma-4-e4b-it-4bit}"
NEMOTRON_MODEL="${R102_NEMOTRON_MODEL:-$HOME/models/Nemotron-3.5-Bolt-E4B-4bit}"
QWEN35_MODEL="${R102_QWEN35_MODEL:-$HOME/.cache/huggingface/hub/models--mlx-community--Qwen3.5-4B-4bit/snapshots/0e7ffd5c629ef7719d4cbc04069232580bfa9d9c}"
LLAMA32_MODEL="${R102_LLAMA32_MODEL:-$HOME/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e}"
MISTRAL_MODEL="${R102_MISTRAL_MODEL:-$HOME/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5}"
LLAMA31_MODEL="${R102_LLAMA31_MODEL:-$HOME/.cache/huggingface/hub/models--mlx-community--Llama-3.1-8B-Instruct-4bit/snapshots/90215b22ec18e72f623dde2ea7af4097025160e2}"
CAP_S="${R102_RUN_CAP_S:-150}"
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
unset PYTHONPATH MLX_SDPA_NO_WMMA FA_PROFILE MLX_ROCM_LAYOUT_FUSED_STAGING
ulimit -c 0
mkdir -p "$A/raw" "$A/logs" "$A/results"
log() { printf '%s\n' "$*" | tee -a "$A/session.log"; }
fail() { log "R102-ABORT $*"; exit 1; }
for path in "$PY" "$PROBE" "$BASELINE_PYROOT/mlx/lib/libmlx.so" "$SHIPPED_PYROOT/mlx/lib/libmlx.so" "$PHI4_MODEL" "$GEMMA_MODEL" "$NEMOTRON_MODEL" "$QWEN35_MODEL" "$LLAMA32_MODEL" "$MISTRAL_MODEL" "$LLAMA31_MODEL"; do test -e "$path" || fail "missing $path"; done
test "$(git -C "$BASELINE_REPO" rev-parse HEAD)" = "$BASELINE_HEAD" || fail 'baseline head mismatch'
test "$(git -C "$SHIPPED_REPO" rev-parse HEAD)" = "$SHIPPED_HEAD" || fail 'shipped head mismatch'
test -z "$(git -C "$BASELINE_REPO" status --porcelain)" || fail 'baseline worktree not clean'
test -z "$(git -C "$SHIPPED_REPO" status --porcelain)" || fail 'shipped worktree not clean'
test "$(md5sum "$BASELINE_PYROOT/mlx/lib/libmlx.so" | cut -d' ' -f1)" = "$BASELINE_MD5" || fail 'baseline wheel mismatch'
test "$(md5sum "$SHIPPED_PYROOT/mlx/lib/libmlx.so" | cut -d' ' -f1)" = "$SHIPPED_MD5" || fail 'shipped wheel mismatch'
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then fail 'gpu.lock.1 held by another job'; fi
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
START_EPOCH=$(date +%s)
FAILED=0
write_env() {
  local done_iso done_epoch elapsed
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ); done_epoch=$(date +%s); elapsed=$((done_epoch - START_EPOCH))
  { printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\nelapsed_s=%s\ncap_s=%s\nfailed=%s\n' "$START_ISO" "$START_EPOCH" "$done_iso" "$done_epoch" "$elapsed" "$CAP_S" "$FAILED"; } >"$A/run-session.env"
}
trap write_env EXIT
log "R102-SESSION-START iso=$START_ISO epoch=$START_EPOCH cap_s=$CAP_S measurement_runs=9 phi4_reps=11 board_reps=10"
run_arm() {
  local label=$1 face=$2 repo=$3 pyroot=$4 expected_md5=$5 model=$6 reps=$7 output_gate=$8
  local remaining out start_iso start_epoch rc done_iso done_epoch elapsed
  remaining=$((CAP_S - ($(date +%s) - START_EPOCH)))
  if [ "$remaining" -le 0 ]; then FAILED=1; log "R102-CAP-STOP run=$label"; return 124; fi
  out="$A/raw/$label"; mkdir -p "$out"
  start_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ); start_epoch=$(date +%s)
  log "R102-ARM-START run=$label face=$face repo=$repo wheel_md5=$expected_md5 reps=$reps output_gate=$output_gate timeout_s=$remaining"
  (
    cd "$repo" || exit 1
    env PYTHONPATH="$pyroot" R70_REPO="$repo" R70_EXPECTED_SO_MD5="$expected_md5" R70_BINARY_SOURCE="R102_${label}" R70_REQUIRE_RESIDENCY=1 R70_REPS="$reps" R70_OUTPUT_GATE="$output_gate" \
      timeout "$remaining" "$PY" "$PROBE" "$face" "$model" "$out" unprofiled
  ) >"$A/logs/$label.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" >"$A/results/$label.rc"
  if [ -f "$out/$face-unprofiled.json" ]; then cp "$out/$face-unprofiled.json" "$A/results/$label.json"; fi
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ); done_epoch=$(date +%s); elapsed=$((done_epoch - start_epoch))
  { printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\nelapsed_s=%s\nrc=%s\n' "$start_iso" "$start_epoch" "$done_iso" "$done_epoch" "$elapsed" "$rc"; } >"$A/results/$label.env"
  log "R102-ARM-DONE run=$label face=$face elapsed_s=$elapsed rc=$rc"
  if [ "$rc" -ne 0 ]; then FAILED=1; return "$rc"; fi
  return 0
}
run_arm phi4-baseline-a phi4-mini "$BASELINE_REPO" "$BASELINE_PYROOT" "$BASELINE_MD5" "$PHI4_MODEL" 11 1 || exit $?
run_arm phi4-shipped phi4-mini "$SHIPPED_REPO" "$SHIPPED_PYROOT" "$SHIPPED_MD5" "$PHI4_MODEL" 11 1 || exit $?
run_arm phi4-baseline-b phi4-mini "$BASELINE_REPO" "$BASELINE_PYROOT" "$BASELINE_MD5" "$PHI4_MODEL" 11 1 || exit $?
run_arm gemma-4-e4b-shipped gemma-4-e4b "$SHIPPED_REPO" "$SHIPPED_PYROOT" "$SHIPPED_MD5" "$GEMMA_MODEL" 10 0 || exit $?
run_arm nemotron-e4b-shipped nemotron-e4b "$SHIPPED_REPO" "$SHIPPED_PYROOT" "$SHIPPED_MD5" "$NEMOTRON_MODEL" 10 0 || exit $?
run_arm qwen35-4b-shipped qwen35-4b "$SHIPPED_REPO" "$SHIPPED_PYROOT" "$SHIPPED_MD5" "$QWEN35_MODEL" 10 0 || exit $?
run_arm llama32-3b-shipped llama32-3b "$SHIPPED_REPO" "$SHIPPED_PYROOT" "$SHIPPED_MD5" "$LLAMA32_MODEL" 10 0 || exit $?
run_arm mistral-7b-shipped mistral-7b "$SHIPPED_REPO" "$SHIPPED_PYROOT" "$SHIPPED_MD5" "$MISTRAL_MODEL" 10 0 || exit $?
run_arm llama31-8b-shipped llama31-8b "$SHIPPED_REPO" "$SHIPPED_PYROOT" "$SHIPPED_MD5" "$LLAMA31_MODEL" 10 0 || exit $?
log "R102-SESSION-DONE iso=$(date -u +%Y-%m-%dT%H:%M:%SZ) failed=$FAILED"
exit "$FAILED"
