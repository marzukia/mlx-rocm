#!/bin/bash
set -u
export TMPDIR=/var/tmp
SCRIPT_DIR=${R144_SCRIPT_DIR:-$HOME/r144-window/evidence/p13-1218/r144-window/scripts}
A=${R144_ARTIFACT_DIR:-$HOME/r144-attempt1}
W=${R144_SOURCE_DIR:-$HOME/r144-window}
OUT=${R144_SWEEP_DIR:-$HOME/r144-sweep}
REFERENCE=${R144_R124_SWEEP_DIR:-$HOME/r124-sweep/flag0}
PYROOT=$A/venv/lib/python3.14/site-packages
DEPS=$A/deps
PY=$A/venv/bin/python
MD5=$(cat "$A/wheel.so.md5")
HEAD=$(cat "$A/candidate.head")
mkdir -p "$OUT"
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
START_EPOCH=$(date +%s)
FAILED=0
INVARIANT_RC=NOT_RUN
STRICT_RC=NOT_RUN
log() { printf '%s\n' "$*" | tee -a "$OUT/session.log"; }
finish() {
  rc=$?
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  done_epoch=$(date +%s)
  elapsed=$((done_epoch - START_EPOCH))
  {
    printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\n' "$START_ISO" "$START_EPOCH" "$done_iso" "$done_epoch"
    printf 'elapsed_s=%s\nfailed=%s\nrc=%s\nwheel_md5=%s\ninvariant_rc=%s\nstrict_rc=%s\nwall_sessions=NOT_RUN\n' "$elapsed" "$FAILED" "$rc" "$MD5" "$INVARIANT_RC" "$STRICT_RC"
  } >"$OUT/session.env"
  log "R144-INVARIANT-FIRST-DONE iso=$done_iso epoch=$done_epoch elapsed_s=$elapsed failed=$FAILED rc=$rc"
}
trap finish EXIT
log "R144-INVARIANT-FIRST-START iso=$START_ISO epoch=$START_EPOCH wheel_md5=$MD5"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PYROOT:$DEPS" R116_EXPECTED_SO_MD5="$MD5" ROCR_VISIBLE_DEVICES=0
ulimit -c 0
exec 9>>$HOME/gpu.lock.1
if ! flock -n 9; then FAILED=1; log 'R144-INVARIANT-FIRST-ABORT gpu.lock.1 held'; exit 1; fi
printf 'r144-invariant-first\n' >&9
for path in "$PY" "$PYROOT/mlx/lib/libmlx.so" "$SCRIPT_DIR/r144_sweep.py" "$SCRIPT_DIR/r144_invariant.py" "$SCRIPT_DIR/r144_sweep_compare.py" "$SCRIPT_DIR/r144_gate.py"; do
  [ -e "$path" ] || { FAILED=1; log "R144-INVARIANT-FIRST-ABORT missing=$path"; exit 1; }
done
[ "$(git -C "$W" rev-parse HEAD)" = "$HEAD" ] || { FAILED=1; log 'R144-INVARIANT-FIRST-ABORT head mismatch'; exit 1; }
[ -z "$(git -C "$W" status --porcelain)" ] || { FAILED=1; log 'R144-INVARIANT-FIRST-ABORT dirty source'; exit 1; }
[ "$(md5sum "$PYROOT/mlx/lib/libmlx.so" | cut -d' ' -f1)" = "$MD5" ] || { FAILED=1; log 'R144-INVARIANT-FIRST-ABORT wheel mismatch'; exit 1; }
run_arm() {
  flag_value=$1
  remaining=$((240 - ($(date +%s) - START_EPOCH)))
  if [ "$remaining" -le 0 ]; then FAILED=1; log "R144-SWEEP-CAP-STOP flag=$flag_value"; return 124; fi
  if [ "$flag_value" = 1 ]; then flag_env='env MLX_ROCM_RETILE_ATTENTION=1'; else flag_env='env -u MLX_ROCM_RETILE_ATTENTION'; fi
  log "R144-SWEEP-ARM-START flag_value=$flag_value timeout_s=$remaining cases=11"
  (cd "$W" && $flag_env timeout "$remaining" "$PY" "$SCRIPT_DIR/r144_sweep.py" "$OUT/flag$flag_value") >"$OUT/flag$flag_value.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" >"$OUT/flag$flag_value.rc"
  log "R144-SWEEP-ARM-DONE flag_value=$flag_value rc=$rc"
  if [ "$rc" -ne 0 ]; then FAILED=1; return "$rc"; fi
  return 0
}
run_arm 0 || exit $?
"$PY" "$SCRIPT_DIR/r144_invariant.py" "$OUT/flag0" "$REFERENCE" "$OUT/invariant" >"$OUT/invariant.log" 2>&1
INVARIANT_RC=$?
if [ "$INVARIANT_RC" -ne 0 ]; then FAILED=1; cat "$OUT/invariant.log"; exit "$INVARIANT_RC"; fi
cat "$OUT/invariant.log"
run_arm 1 || exit $?
"$PY" "$SCRIPT_DIR/r144_sweep_compare.py" "$OUT/flag0" "$OUT/flag1" "$OUT/analysis.json" >"$OUT/compare.log" 2>&1
compare_rc=$?
"$PY" "$SCRIPT_DIR/r144_gate.py" "$OUT/analysis.json" "$OUT/gate.json" >>"$OUT/compare.log" 2>&1
STRICT_RC=$?
if [ "$compare_rc" -ne 0 ] || [ "$STRICT_RC" -ne 0 ]; then FAILED=1; fi
cat "$OUT/compare.log"
if [ "$compare_rc" -ne 0 ]; then exit "$compare_rc"; fi
exit "$STRICT_RC"
