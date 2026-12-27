#!/bin/bash
set -u
ROOT=${R167_ROOT:?}
REPO=${R167_REPO:?}
VENV=${R167_VENV:?}
DEPS=${R167_DEPS:?}
PROBE=${R167_PROBE:?}
MODEL=${R167_MODEL:?}
LLAMA_MODEL=${R167_LLAMA_MODEL:?}
LLAMA_PROMPT=${R167_LLAMA_PROMPT:?}
MD5=${R167_EXPECTED_MD5:?}
HEAD=${R167_EXPECTED_HEAD:?}
CAP_S=${R167_CAP_S:-300}
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
unset PYTHONPATH MLX_SDPA_NO_WMMA FA_PROFILE R140_PROMPT_JSON R141_PROMPT_JSON MLX_ROCM_R159 MLX_ROCM_RETILE_ATTENTION
ulimit -c 0
if [ -d "$ROOT" ] && [ -n "$(find "$ROOT" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
  printf 'R167-ABORT output_dir_nonempty dir=%s\n' "$ROOT"
  exit 2
fi
mkdir -p "$ROOT/raw" "$ROOT/logs" "$ROOT/results"
PYROOT=$VENV/lib/python3.14/site-packages
PY=$VENV/bin/python
for path in "$PY" "$PROBE" "$PYROOT/mlx/lib/libmlx.so" "$MODEL" "$LLAMA_MODEL" "$LLAMA_PROMPT"; do
  [ -e "$path" ] || { printf 'R167-ABORT missing=%s\n' "$path"; exit 1; }
done
[ "$(md5sum "$PYROOT/mlx/lib/libmlx.so" | cut -d' ' -f1)" = "$MD5" ] || { printf 'R167-ABORT wheel_mismatch\n'; exit 1; }
[ "$(git -C "$REPO" rev-parse HEAD)" = "$HEAD" ] || { printf 'R167-ABORT repo_head_mismatch\n'; exit 1; }
[ -z "$(git -C "$REPO" status --porcelain)" ] || { printf 'R167-ABORT repo_not_clean\n'; exit 1; }
exec 9>>$HOME/gpu.lock.1
if ! flock -n 9; then printf 'R167-ABORT gpu_lock_held\n'; exit 4; fi
printf '%s\n' 'r167-card' >&9
START_EPOCH=$(date +%s)
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
FAILED=0
CAP_STOPPED=0
log() { printf '%s\n' "$*" | tee -a "$ROOT/session.log"; }
finish() {
  rc=$?
  [ "$rc" -eq 0 ] || FAILED=1
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  done_epoch=$(date +%s)
  {
    printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\n' "$START_ISO" "$START_EPOCH" "$done_iso" "$done_epoch"
    printf 'elapsed_s=%s\nfailed=%s\nrc=%s\nwheel_md5=%s\nsource_head=%s\ncap_s=%s\ncap_stopped=%s\nbuild=false\ngpu_used=true\n' "$((done_epoch-START_EPOCH))" "$FAILED" "$rc" "$MD5" "$HEAD" "$CAP_S" "$CAP_STOPPED"
  } >"$ROOT/session.env"
  log "R167-SESSION-DONE iso=$done_iso elapsed_s=$((done_epoch-START_EPOCH)) rc=$rc failed=$FAILED cap_stopped=$CAP_STOPPED"
}
trap finish EXIT
log "R167-START iso=$START_ISO cap_s=$CAP_S wheel_md5=$MD5 head=$HEAD reps=10 cold_excluded=1"
run_arm() {
  label=$1
  face=$2
  model=$3
  flag=$4
  prompt=$5
  elapsed=$(( $(date +%s) - START_EPOCH ))
  remaining=$(( CAP_S - elapsed ))
  if [ "$remaining" -le 0 ]; then
    CAP_STOPPED=1
    FAILED=1
    log "R167-CAP-STOP label=$label elapsed_s=$elapsed"
    return 124
  fi
  timeout_s=$remaining
  if [ "$timeout_s" -gt 90 ]; then timeout_s=90; fi
  out="$ROOT/raw/$label"
  logfile="$ROOT/logs/$label.log"
  if [ -d "$out" ] && [ -n "$(find "$out" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
    log "R167-ABORT arm_output_nonempty label=$label dir=$out"
    FAILED=1
    return 2
  fi
  mkdir -p "$out"
  log "R167-ARM-START label=$label face=$face venv=$VENV wheel_md5=$MD5 flag=MLX_ROCM_R159 value=$flag dynamic_smem_required=true timeout_s=$timeout_s"
  (
    cd "$REPO" || exit 1
    env MLX_ROCM_RETILE_ATTENTION=0 MLX_ROCM_R159="$flag" PYTHONPATH="$PYROOT:$DEPS" R89_PYROOT="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE="R167_$label" R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=1 MLX_ROCM_QMM_PATH_TRACE=1 R140_PROMPT_JSON="$prompt" R141_PROMPT_JSON="$prompt" \
      timeout "$timeout_s" "$PY" "$PROBE" "$face" "$model" "$out" unprofiled
  ) >"$logfile" 2>&1
  rc=$?
  printf '%s\n' "$rc" >"$ROOT/results/$label.rc"
  result="$out/$face-unprofiled.json"
  if [ -f "$result" ]; then cp "$result" "$ROOT/results/$label.json"; fi
  [ "$rc" -eq 0 ] || FAILED=1
  log "R167-ARM-DONE label=$label face=$face rc=$rc"
  return "$rc"
}
run_arm round1-control phi4-mini "$MODEL" 0 "" || true
run_arm round1-candidate phi4-mini "$MODEL" 1 "" || true
run_arm round2-candidate phi4-mini "$MODEL" 1 "" || true
run_arm round2-control phi4-mini "$MODEL" 0 "" || true
run_arm llama32-fixed llama32-3b "$LLAMA_MODEL" 1 "$LLAMA_PROMPT" || true
exit "$FAILED"
