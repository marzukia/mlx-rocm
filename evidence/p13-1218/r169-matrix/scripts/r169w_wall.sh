#!/bin/bash
set -u
ROOT=${R169W_ROOT:?}
REPO=${R169W_REPO:?}
VENV=${R169W_VENV:?}
DEPS=${R169W_DEPS:?}
PROBE=${R169W_PROBE:?}
MODEL=${R169W_MODEL:?}
MD5=${R169W_EXPECTED_MD5:?}
HEAD=${R169W_EXPECTED_HEAD:?}
CAP_S=${R169W_CAP_S:-480}
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
unset PYTHONPATH MLX_SDPA_NO_WMMA FA_PROFILE R140_PROMPT_JSON R141_PROMPT_JSON MLX_ROCM_R159 MLX_ROCM_RETILE_ATTENTION
ulimit -c 0
if [ -d "$ROOT" ] && [ -n "$(find "$ROOT" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
  printf 'R169W-ABORT output_dir_nonempty dir=%s\n' "$ROOT"
  exit 2
fi
mkdir -p "$ROOT/raw" "$ROOT/logs" "$ROOT/results"
PYROOT=$VENV/lib/python3.14/site-packages
PY=$VENV/bin/python
for path in "$PY" "$PROBE" "$PYROOT/mlx/lib/libmlx.so" "$MODEL"; do
  [ -e "$path" ] || { printf 'R169W-ABORT missing=%s\n' "$path"; exit 1; }
done
[ "$(md5sum "$PYROOT/mlx/lib/libmlx.so" | cut -d' ' -f1)" = "$MD5" ] || { printf 'R169W-ABORT wheel_mismatch\n'; exit 1; }
[ "$(git -C "$REPO" rev-parse HEAD)" = "$HEAD" ] || { printf 'R169W-ABORT repo_head_mismatch\n'; exit 1; }
[ -z "$(git -C "$REPO" status --porcelain)" ] || { printf 'R169W-ABORT repo_not_clean\n'; exit 1; }
exec 9>>$HOME/gpu.lock.1
if ! flock -n 9; then printf 'R169W-ABORT gpu_lock_held\n'; exit 4; fi
printf '%s\n' 'r169w-card' >&9
START_EPOCH=$(date +%s)
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
FAILED=0
CAP_STOPPED=0
GATE1=NOT_RUN
GATE2=NOT_RUN
GATE3=NOT_RUN
log() { printf '%s\n' "$*" | tee -a "$ROOT/session.log" -a $HOME/r169-build-final/terminal.md; }
finish() {
  rc=$?
  [ "$rc" -eq 0 ] || FAILED=1
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  done_epoch=$(date +%s)
  {
    printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\n' "$START_ISO" "$START_EPOCH" "$done_iso" "$done_epoch"
    printf 'elapsed_s=%s\nfailed=%s\nrc=%s\nwheel_md5=%s\nsource_head=%s\ncap_s=%s\ncap_stopped=%s\nbuild=true\ngpu_used=true\ngate1=%s\ngate2=%s\ngate3=%s\n' "$((done_epoch-START_EPOCH))" "$FAILED" "$rc" "$MD5" "$HEAD" "$CAP_S" "$CAP_STOPPED" "$GATE1" "$GATE2" "$GATE3"
  } >"$ROOT/session.env"
  log "R169W-SESSION-DONE iso=$done_iso elapsed_s=$((done_epoch-START_EPOCH)) rc=$rc failed=$FAILED cap_stopped=$CAP_STOPPED gate1=$GATE1 gate2=$GATE2 gate3=$GATE3"
}
trap finish EXIT
log "R169W-START iso=$START_ISO cap_s=$CAP_S wheel_md5=$MD5 head=$HEAD reps=10 cold_excluded=1"
run_arm() {
  label=$1
  flag=$2
  reps=$3
  output_gate=$4
  elapsed=$(( $(date +%s) - START_EPOCH ))
  remaining=$(( CAP_S - elapsed ))
  if [ "$remaining" -le 0 ]; then
    CAP_STOPPED=1
    FAILED=1
    log "R169W-CAP-STOP label=$label elapsed_s=$elapsed"
    return 124
  fi
  timeout_s=$remaining
  if [ "$timeout_s" -gt 90 ]; then timeout_s=90; fi
  out="$ROOT/raw/$label"
  logfile="$ROOT/logs/$label.log"
  if [ -d "$out" ] && [ -n "$(find "$out" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
    log "R169W-ABORT arm_output_nonempty label=$label dir=$out"
    FAILED=1
    return 2
  fi
  mkdir -p "$out"
  log "R169W-ARM-START label=$label face=phi4-mini venv=$VENV wheel_md5=$MD5 flag=MLX_ROCM_R159 value=$flag dynamic_smem_required=true reps=$reps output_gate=$output_gate timeout_s=$timeout_s"
  (
    cd "$REPO" || exit 1
    env MLX_ROCM_RETILE_ATTENTION=0 MLX_ROCM_R159=1 MLX_ROCM_QMM_FUSED_UNPACK=1 MLX_ROCM_QMM_ROW_REUSE="$flag" PYTHONPATH="$PYROOT:$DEPS" R89_PYROOT="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE="R169W_$label" R70_REQUIRE_RESIDENCY=1 R70_REPS="$reps" R70_OUTPUT_GATE="$output_gate" MLX_ROCM_QMM_PATH_TRACE=1 \
      timeout "$timeout_s" "$PY" "$PROBE" phi4-mini "$MODEL" "$out" unprofiled
  ) >"$logfile" 2>&1
  rc=$?
  printf '%s\n' "$rc" >"$ROOT/results/$label.rc"
  result="$out/phi4-mini-unprofiled.json"
  if [ -f "$result" ]; then cp "$result" "$ROOT/results/$label.json"; fi
  [ "$rc" -eq 0 ] || FAILED=1
  log "R169W-ARM-DONE label=$label rc=$rc"
  return "$rc"
}
json_value() {
  "$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(eval(sys.argv[2]))' "$1" "$2"
}
run_arm gate-control 0 1 1 || true
run_arm gate-candidate 1 1 1 || true
candidate_log="$ROOT/logs/gate-candidate.log"
layout=$(grep 'blocks_per_CU=' "$candidate_log" | tail -1 || true)
smem=$(printf '%s\n' "$layout" | sed -n 's/.*dynamic_smem=\([0-9][0-9]*\).*/\1/p')
blocks=$(printf '%s\n' "$layout" | sed -n 's/.*blocks_per_CU=\([0-9][0-9]*\).*/\1/p')
if [ -n "$smem" ] && [ -n "$blocks" ] && [ "$smem" -le 16384 ] && [ "$blocks" -eq 4 ]; then
  GATE1=PASS
else
  GATE1=FAIL
  log "R169W-GATE1-FAIL dynamic_smem=${smem:-MISSING} blocks_per_CU=${blocks:-MISSING}"
  exit 1
fi
log "R169W-GATE1-PASS dynamic_smem=$smem blocks_per_CU=$blocks"
control_json="$ROOT/results/gate-control.json"
candidate_json="$ROOT/results/gate-candidate.json"
if [ ! -f "$control_json" ] || [ ! -f "$candidate_json" ]; then
  GATE2=FAIL
  log 'R169W-GATE2-FAIL missing exactness JSON'
  exit 1
fi
control_stream=$(json_value "$control_json" 'd["output_gate"]["identity_1token"]["stream_sha"]')
candidate_stream=$(json_value "$candidate_json" 'd["output_gate"]["identity_1token"]["stream_sha"]')
control_logits=$(json_value "$control_json" 'd["output_gate"]["identity_8token"]["logits_sha256"]')
candidate_logits=$(json_value "$candidate_json" 'd["output_gate"]["identity_8token"]["logits_sha256"]')
if [ "$control_stream" = 3cb65cad26f0a517 ] && [ "$candidate_stream" = 3cb65cad26f0a517 ] && [ "$control_logits" = db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 ] && [ "$candidate_logits" = db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 ]; then
  GATE2=PASS
else
  GATE2=FAIL
  log "R169W-GATE2-FAIL control_stream=$control_stream candidate_stream=$candidate_stream control_logits=$control_logits candidate_logits=$candidate_logits"
  exit 1
fi
log "R169W-GATE2-PASS stream=$candidate_stream logits=$candidate_logits"
run_arm round1-control 0 10 0 || true
run_arm round1-candidate 1 10 0 || true
run_arm round2-candidate 1 10 0 || true
run_arm round2-control 0 10 0 || true
GATE3=RUN
exit "$FAILED"
