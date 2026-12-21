#!/bin/bash
set -u
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export TMPDIR=/var/tmp
A=${R147_ARTIFACT_DIR:-$HOME/r144-attempt1}
W=${R147_SOURCE_DIR:-$HOME/r144-window}
OUT=${R147_OUT:-$HOME/r147-sweep}
PYROOT=$A/venv/lib/python3.14/site-packages
DEPS=$A/deps
PY=$A/venv/bin/python
MD5=$(cat "$A/wheel.so.md5")
EXPECTED_MD5=5fb3dee0c7682c98bb443c9a7b23d135
EXPECTED_HEAD=89b39a4b1fb1fa91523c153d5bbca00fe922ff36
CAP_S=${R147_CAP_S:-60}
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
    printf 'elapsed_s=%s\nfailed=%s\nrc=%s\nwheel_md5=%s\nbuild=false\nproduct_change=NONE\ngpu_used=true\n' "$elapsed" "$FAILED" "$rc" "$MD5"
  } >"$OUT/session.env"
  log "R147-SESSION-DONE iso=$done_iso epoch=$done_epoch elapsed_s=$elapsed failed=$FAILED rc=$rc"
}
trap finish EXIT
log "R147-START iso=$START_ISO epoch=$START_EPOCH cap_s=$CAP_S wheel_md5=$MD5 source_head=$EXPECTED_HEAD"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PYROOT:$DEPS" R116_EXPECTED_SO_MD5="$MD5" ROCR_VISIBLE_DEVICES=0
ulimit -c 0
exec 9>>$HOME/gpu.lock.1
if ! flock -n 9; then FAILED=1; log 'R147-ABORT gpu.lock.1 held'; exit 1; fi
printf 'r147-d256\n' >&9
for path in "$PY" "$PYROOT/mlx/lib/libmlx.so" "$SCRIPT_DIR/r147_sweep.py" "$SCRIPT_DIR/r70_probe.py" "$SCRIPT_DIR/r144_sweep_compare.py" "$SCRIPT_DIR/r144_row_profile.py" "$SCRIPT_DIR/r147_analyze.py"; do
  [ -e "$path" ] || { FAILED=1; log "R147-ABORT missing=$path"; exit 1; }
done
[ "$MD5" = "$EXPECTED_MD5" ] || { FAILED=1; log "R147-ABORT wheel_file_mismatch=$MD5"; exit 1; }
actual_md5=$(md5sum "$PYROOT/mlx/lib/libmlx.so" | cut -d' ' -f1)
[ "$actual_md5" = "$EXPECTED_MD5" ] || { FAILED=1; log "R147-ABORT wheel_mismatch=$actual_md5"; exit 1; }
actual_head=$(git -C "$W" rev-parse HEAD)
[ "$actual_head" = "$EXPECTED_HEAD" ] || { FAILED=1; log "R147-ABORT source_head_mismatch=$actual_head"; exit 1; }
[ -z "$(git -C "$W" status --porcelain)" ] || { FAILED=1; log 'R147-ABORT dirty source'; exit 1; }
run_arm() {
  flag_value=$1
  remaining=$((CAP_S - ($(date +%s) - START_EPOCH)))
  if [ "$remaining" -le 0 ]; then FAILED=1; log "R147-ARM-DONE flag=$flag_value rc=124 cap_stop=true"; return 124; fi
  if [ "$flag_value" = 1 ]; then flag_env='env MLX_ROCM_RETILE_ATTENTION=1'; else flag_env='env -u MLX_ROCM_RETILE_ATTENTION'; fi
  log "R147-ARM-START flag=$flag_value case=d256 timeout_s=$remaining"
  (cd "$W" && $flag_env timeout "$remaining" "$PY" "$SCRIPT_DIR/r147_sweep.py" "$OUT/flag$flag_value") >"$OUT/flag$flag_value.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" >"$OUT/flag$flag_value.rc"
  log "R147-ARM-DONE flag=$flag_value rc=$rc"
  if [ "$rc" -ne 0 ]; then FAILED=1; return "$rc"; fi
  return 0
}
run_arm 0 || exit $?
run_arm 1 || exit $?
"$PY" "$SCRIPT_DIR/r144_sweep_compare.py" "$OUT/flag0" "$OUT/flag1" "$OUT/analysis.json" >"$OUT/compare.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then FAILED=1; fi
"$PY" "$SCRIPT_DIR/r144_row_profile.py" "$OUT" "$OUT/row-profile" "$MD5" >"$OUT/row-profile.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then FAILED=1; fi
"$PY" "$SCRIPT_DIR/r147_analyze.py" "$OUT" "$MD5" >"$OUT/analyze.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then FAILED=1; fi
cat "$OUT/compare.log"
cat "$OUT/row-profile.log"
cat "$OUT/analyze.log"
exit "$FAILED"
