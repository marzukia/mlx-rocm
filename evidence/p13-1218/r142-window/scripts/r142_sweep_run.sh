#!/bin/bash
set -u
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export TMPDIR=/var/tmp
A=$HOME/r142-attempt1
OUT=$HOME/r142-sweep
PYROOT=$A/venv/lib/python3.14/site-packages
DEPS=$A/deps
PY=$A/venv/bin/python
MD5=$(cat "$A/wheel.so.md5")
mkdir -p "$OUT"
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
    printf 'elapsed_s=%s\nfailed=%s\nrc=%s\n' "$elapsed" "$FAILED" "$rc"
  } >"$OUT/session.env"
  log "R142-SWEEP-SESSION-DONE iso=$done_iso epoch=$done_epoch elapsed_s=$elapsed failed=$FAILED rc=$rc"
}
trap finish EXIT
log "R142-SWEEP-START iso=$START_ISO epoch=$START_EPOCH cap_s=240 wheel_md5=$MD5"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PYROOT:$DEPS" R116_EXPECTED_SO_MD5="$MD5" ROCR_VISIBLE_DEVICES=0
ulimit -c 0
exec 9>>$HOME/gpu.lock.1
if ! flock -n 9; then FAILED=1; log "R142-SWEEP-ABORT gpu.lock.1 held by another job"; exit 1; fi
printf 'r142-sweep\n' >&9
for path in "$PY" "$PYROOT/mlx/lib/libmlx.so" $SCRIPT_DIR/r142_sweep.py $SCRIPT_DIR/r142_sweep_compare.py $SCRIPT_DIR/r142_gate.py; do
  [ -e "$path" ] || { FAILED=1; log "R142-SWEEP-ABORT missing=$path"; exit 1; }
done
actual_md5=$(md5sum "$PYROOT/mlx/lib/libmlx.so" | cut -d' ' -f1)
[ "$actual_md5" = "$MD5" ] || { FAILED=1; log "R142-SWEEP-ABORT wheel_mismatch=$actual_md5"; exit 1; }
run_arm() {
  flag_value=$1
  remaining=$((240 - ($(date +%s) - START_EPOCH)))
  if [ "$remaining" -le 0 ]; then FAILED=1; log "R142-SWEEP-CAP-STOP flag=$flag_value"; return 124; fi
  if [ "$flag_value" = 1 ]; then flag_env='env MLX_ROCM_RETILE_ATTENTION=1'; else flag_env='env -u MLX_ROCM_RETILE_ATTENTION'; fi
  log "R142-SWEEP-ARM-START flag_value=$flag_value timeout_s=$remaining cases=11"
  (cd $HOME/r142-window && $flag_env timeout "$remaining" "$PY" $SCRIPT_DIR/r142_sweep.py "$OUT/flag$flag_value") >"$OUT/flag$flag_value.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" >"$OUT/flag$flag_value.rc"
  log "R142-SWEEP-ARM-DONE flag_value=$flag_value rc=$rc"
  if [ "$rc" -ne 0 ]; then FAILED=1; return "$rc"; fi
  return 0
}
run_arm 0 || exit $?
run_arm 1 || exit $?
"$PY" $SCRIPT_DIR/r142_sweep_compare.py "$OUT/flag0" "$OUT/flag1" "$OUT/analysis.json" >"$OUT/compare.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then FAILED=1; fi
"$PY" $SCRIPT_DIR/r142_gate.py "$OUT/analysis.json" "$OUT/gate.json" >>"$OUT/compare.log" 2>&1
gate_rc=$?
if [ "$gate_rc" -ne 0 ]; then FAILED=1; fi
cat "$OUT/compare.log"
if [ "$rc" -ne 0 ]; then exit "$rc"; fi
exit "$gate_rc"
