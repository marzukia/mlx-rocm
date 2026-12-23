#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export R261_MODE=1
unset R260_MODE R259_MODE
export R255_RUN_ROOT=/var/tmp/r261-runs-20261223
export R255_BANKED_FILE="$SCRIPT_DIR/../banked-board.json"
export R255_OPENING_LOG=/var/tmp/r261-opening.log
export R258_EVAL_MODULE=r261_eval.py
export R258_SESSION_LABEL=R261
export R261_R259_ANALYSIS="$SCRIPT_DIR/../r259-analysis.json"
export TMPDIR=/var/tmp
unset R255_DRY_RUN_ONLY
LOG=/var/tmp/r261-launch.log
RECORD_TIP_FILE="$SCRIPT_DIR/../record-tip"
RECORD_MD5_FILE="$SCRIPT_DIR/../record-md5s"
if [ -e "$R255_RUN_ROOT" ]; then
  echo "R261_ALREADY_BANKED root=$R255_RUN_ROOT" >> "$LOG"
  exit 76
fi
if ! flock -n /var/tmp/gpu.lock.1 -c 'true'; then
  echo "R261_LOCK_HELD" >> "$LOG"
  exit 75
fi
if [ ! -f "$RECORD_TIP_FILE" ] || [ ! -f "$RECORD_MD5_FILE" ]; then
  echo "R261_RECORD_METADATA_MISSING tip=$RECORD_TIP_FILE md5=$RECORD_MD5_FILE" >> "$LOG"
  exit 72
fi
RECORD_TIP="$(cat "$RECORD_TIP_FILE")"
printf 'R261-RECORD-TIP %s\n' "$RECORD_TIP" | tee -a "$LOG"
md5_status=0
while IFS='|' read -r file expected; do
  [ -z "$file" ] && continue
  runtime="$SCRIPT_DIR/scripts/$file"
  if [ ! -f "$runtime" ]; then
    printf 'R261-EXECUTED-MD5 file=%s runtime_md5=MISSING record_md5=%s match=false\n' "$file" "$expected" | tee -a "$LOG"
    md5_status=1
    continue
  fi
  actual="$(md5sum "$runtime" | awk '{print $1}')"
  if [ "$actual" = "$expected" ]; then match=true; else match=false; md5_status=1; fi
  printf 'R261-EXECUTED-MD5 file=%s runtime_md5=%s record_md5=%s match=%s\n' "$file" "$actual" "$expected" "$match" | tee -a "$LOG"
done < "$RECORD_MD5_FILE"
if [ "$md5_status" -ne 0 ]; then
  echo "R261-EXECUTED-MD5-ABORT named_file_mismatch=YES" | tee -a "$LOG"
  exit 73
fi
python3 "$SCRIPT_DIR/scripts/r258_driver.py" 2>&1 | tee -a "$LOG"
