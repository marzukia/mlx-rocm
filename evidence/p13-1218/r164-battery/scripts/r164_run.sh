#!/bin/bash
set -u
ROOT=${R164_ROOT:?}
REPO=${R164_REPO:?}
VENV=${R164_VENV:?}
DEPS=${R164_DEPS:?}
PROBE=${R164_PROBE:?}
MD5=${R164_EXPECTED_MD5:?}
HEAD=${R164_EXPECTED_HEAD:?}
CAP_S=${R164_CAP_S:-720}
FACE_TIMEOUT=${R164_FACE_TIMEOUT:-90}
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
unset PYTHONPATH MLX_SDPA_NO_WMMA FA_PROFILE R140_PROMPT_JSON R141_PROMPT_JSON MLX_ROCM_R159 MLX_ROCM_RETILE_ATTENTION
ulimit -c 0
if [ -d "$ROOT" ] && [ -n "$(find "$ROOT" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
  printf 'R164-ABORT output_dir_nonempty dir=%s\n' "$ROOT"
  exit 2
fi
mkdir -p "$ROOT/results"
PYROOT=$VENV/lib/python3.14/site-packages
PY=$VENV/bin/python
for path in "$PY" "$PROBE" "$PYROOT/mlx/lib/libmlx.so"; do
  [ -e "$path" ] || { printf 'R164-ABORT missing=%s\n' "$path"; exit 1; }
done
[ "$(md5sum "$PYROOT/mlx/lib/libmlx.so" | cut -d' ' -f1)" = "$MD5" ] || { printf 'R164-ABORT wheel_mismatch\n'; exit 1; }
[ "$(git -C "$REPO" rev-parse HEAD)" = "$HEAD" ] || { printf 'R164-ABORT repo_head_mismatch\n'; exit 1; }
[ -z "$(git -C "$REPO" status --porcelain)" ] || { printf 'R164-ABORT repo_not_clean\n'; exit 1; }
exec 9>>$HOME/gpu.lock.1
if ! flock -n 9; then printf 'R164-ABORT gpu_lock_held\n'; exit 4; fi
printf '%s\n' 'r164-seven-face' >&9
START_EPOCH=$(date +%s)
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
FAILED=0
CAP_STOPPED=0
BATTERY_COMPLETE=1
FINAL_RC=0
log() { printf '%s\n' "$*" | tee -a "$ROOT/session.log"; }
finish() {
  rc=$?
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  done_epoch=$(date +%s)
  {
    printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\n' "$START_ISO" "$START_EPOCH" "$done_iso" "$done_epoch"
    printf 'elapsed_s=%s\nfailed=%s\nrc=%s\nwheel_md5=%s\nsource_head=%s\ncap_s=%s\ncap_stopped=%s\nbattery_complete=%s\nbuild=false\ngpu_used=true\n' "$((done_epoch-START_EPOCH))" "$FAILED" "$rc" "$MD5" "$HEAD" "$CAP_S" "$CAP_STOPPED" "$BATTERY_COMPLETE"
  } >"$ROOT/session.env"
  log "R164-SESSION-DONE iso=$done_iso elapsed_s=$((done_epoch-START_EPOCH)) rc=$rc failed=$FAILED cap_stopped=$CAP_STOPPED"
}
trap finish EXIT
printf 'R164-OUTPUT dir=%s\n' "$ROOT"
log "R164-START iso=$START_ISO cap_s=$CAP_S face_timeout_s=$FACE_TIMEOUT wheel_md5=$MD5 head=$HEAD reps=10 cold_excluded=1 cross_build_label=R162_95E085C"
run_face() {
  face=$1
  model=$2
  if [ "$CAP_STOPPED" -eq 1 ]; then return 0; fi
  elapsed=$(( $(date +%s) - START_EPOCH ))
  remaining=$(( CAP_S - elapsed ))
  if [ "$remaining" -le 0 ]; then
    CAP_STOPPED=1
    BATTERY_COMPLETE=0
    FINAL_RC=124
    log "R164-CAP-STOP face=$face elapsed_s=$elapsed"
    return 0
  fi
  timeout_s=$remaining
  if [ "$timeout_s" -gt "$FACE_TIMEOUT" ]; then timeout_s=$FACE_TIMEOUT; fi
  out="$ROOT/$face-raw"
  logfile="$ROOT/$face.log"
  if [ -d "$out" ] && [ -n "$(find "$out" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
    log "R164-ABORT arm_output_nonempty face=$face dir=$out"
    FAILED=$((FAILED+1))
    return 0
  fi
  if [ ! -d "$model" ]; then
    log "R164-ARM-MISSING face=$face model=$model"
    FAILED=$((FAILED+1))
    return 0
  fi
  mkdir -p "$out"
  log "R164-ARM-START face=$face timeout_s=$timeout_s output=$out cross_build_label=R162_95E085C"
  (
    cd "$REPO" || exit 1
    env PYTHONPATH="$PYROOT:$DEPS" R89_PYROOT="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE="R164_$face" R70_REQUIRE_RESIDENCY=0 R70_REPS=10 R70_OUTPUT_GATE=1 MLX_ROCM_QMM_PATH_TRACE=1 \
      timeout "$timeout_s" "$PY" "$PROBE" "$face" "$model" "$out" unprofiled
  ) >"$logfile" 2>&1
  rc=$?
  printf '%s\n' "$rc" >"$ROOT/results/$face.rc"
  if [ -f "$out/$face-unprofiled.json" ]; then cp "$out/$face-unprofiled.json" "$ROOT/results/$face.json"; fi
  [ "$rc" -eq 0 ] || FAILED=$((FAILED+1))
  log "R164-ARM-DONE face=$face rc=$rc"
  return 0
}
run_face llama32-3b "$HOME/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e"
run_face phi4-mini "$HOME/models/Phi-4-mini-instruct-q8full"
run_face mistral-7b "$HOME/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5"
run_face llama31-8b "$HOME/.cache/huggingface/hub/models--mlx-community--Llama-3.1-8B-Instruct-4bit/snapshots/90215b22ec18e72f623dde2ea7af4097025160e2"
run_face gemma-4-e4b "$HOME/models/gemma-4-e4b-it-4bit"
run_face qwen35-4b "$HOME/.cache/huggingface/hub/models--mlx-community--Qwen3.5-4B-4bit/snapshots/0e7ffd5c629ef7719d4cbc04069232580bfa9d9c"
run_face nemotron-e4b "$HOME/models/Nemotron-3.5-Bolt-E4B-4bit"
exit "$FINAL_RC"
