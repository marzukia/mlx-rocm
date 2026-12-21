#!/bin/bash
set -u
export TMPDIR=/var/tmp
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
A=${R145_ARTIFACT_DIR:-$HOME/r142-attempt1}
W=${R145_SOURCE_DIR:-$HOME/r142-window}
OUT=${R145_WALL_DIR:-$HOME/r145-wall}
PYROOT=$A/venv/lib/python3.14/site-packages
DEPS=$A/deps
PY=$A/venv/bin/python
MD5=$(cat "$A/wheel.so.md5")
HEAD=$(cat "$A/candidate.head")
MODEL=${R145_MODEL:-$HOME/models/Phi-4-mini-instruct-q8full}
PROMPT=${R145_PROMPT_JSON:-$A/phi4-prompt.json}
CAP_S=${R145_WALL_CAP_S:-240}
mkdir -p "$OUT/raw" "$OUT/logs" "$OUT/results"
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
START_EPOCH=$(date +%s)
FAILED=0
log() { printf '%s\n' "$*" | tee -a "$OUT/session.log"; }
finish() {
  rc=$?
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  done_epoch=$(date +%s)
  elapsed=$((done_epoch - START_EPOCH))
  {
    printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\n' "$START_ISO" "$START_EPOCH" "$done_iso" "$done_epoch"
    printf 'elapsed_s=%s\nfailed=%s\nrc=%s\nwheel_md5=%s\ngpu_used=true\nbuild=false\npaired_sessions=s1,s2\nbar_min_delta_ms=6\n' "$elapsed" "$FAILED" "$rc" "$MD5"
  } >"$OUT/session.env"
  log "R145-WALL-SESSION-DONE iso=$done_iso epoch=$done_epoch elapsed_s=$elapsed failed=$FAILED rc=$rc"
}
trap finish EXIT
log "R145-WALL-SESSION-START iso=$START_ISO epoch=$START_EPOCH cap_s=$CAP_S sessions=s1,s2"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PYROOT:$DEPS" ROCR_VISIBLE_DEVICES=0
ulimit -c 0
exec 9>>$HOME/gpu.lock.1
if ! flock -n 9; then FAILED=1; log 'R145-WALL-ABORT gpu.lock.1 held'; exit 1; fi
printf 'r145-wall\n' >&9
for path in "$PY" "$SCRIPT_DIR/r70_probe.py" "$MODEL" "$PROMPT" "$PYROOT/mlx/lib/libmlx.so"; do
  [ -e "$path" ] || { FAILED=1; log "R145-WALL-ABORT missing=$path"; exit 1; }
done
[ "$(git -C "$W" rev-parse HEAD)" = "$HEAD" ] || { FAILED=1; log 'R145-WALL-ABORT head mismatch'; exit 1; }
[ -z "$(git -C "$W" status --porcelain)" ] || { FAILED=1; log 'R145-WALL-ABORT dirty source'; exit 1; }
[ "$(md5sum "$PYROOT/mlx/lib/libmlx.so" | cut -d' ' -f1)" = "$MD5" ] || { FAILED=1; log 'R145-WALL-ABORT wheel mismatch'; exit 1; }
run_arm() {
  run_name=$1
  flag_value=$2
  remaining=$((CAP_S - ($(date +%s) - START_EPOCH)))
  if [ "$remaining" -le 0 ]; then FAILED=1; log "R145-WALL-CAP-STOP run=$run_name"; return 124; fi
  if [ "$flag_value" = 1 ]; then flag_env='env MLX_ROCM_RETILE_ATTENTION=1'; else flag_env='env -u MLX_ROCM_RETILE_ATTENTION'; fi
  out="$OUT/raw/$run_name"
  logfile="$OUT/logs/$run_name.log"
  mkdir -p "$out"
  log "R145-WALL-ARM-START run=$run_name flag_value=$flag_value timeout_s=$remaining reps=10 cold_excluded=1 wheel_md5=$MD5"
  (
    cd "$W" || exit 1
    $flag_env PYTHONPATH="$PYROOT:$DEPS" R89_PYROOT="$PYROOT" R70_REPO="$W" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE="R145_${run_name}" R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=1 R141_PROMPT_JSON="$PROMPT" MLX_ROCM_QMM_PATH_TRACE=1 \
      timeout "$remaining" "$PY" "$SCRIPT_DIR/r70_probe.py" phi4-mini "$MODEL" "$out" unprofiled
  ) >"$logfile" 2>&1
  rc=$?
  printf '%s\n' "$rc" >"$OUT/results/$run_name.rc"
  if [ -f "$out/phi4-mini-unprofiled.json" ]; then cp "$out/phi4-mini-unprofiled.json" "$OUT/results/$run_name.json"; fi
  occupancy=$(grep -o 'blocks_per_CU=[0-9][0-9]*' "$logfile" | head -n 1 | cut -d= -f2)
  registers=$(grep -o 'registers=[0-9][0-9]*' "$logfile" | head -n 1 | cut -d= -f2)
  dynamic=$(grep -o 'dynamic_smem=[0-9][0-9]*' "$logfile" | head -n 1 | cut -d= -f2)
  log "R145-WALL-ARM-DONE run=$run_name flag_value=$flag_value rc=$rc blocks_per_CU=${occupancy:-unavailable} registers=${registers:-unavailable} dynamic_smem=${dynamic:-unavailable}"
  if [ "$rc" -ne 0 ]; then FAILED=1; return "$rc"; fi
  return 0
}
run_pair() {
  session=$1
  run_arm "$session-control-unprofiled" 0 || exit $?
  run_arm "$session-candidate-unprofiled" 1 || exit $?
}
run_pair s1
run_pair s2
exit "$FAILED"
