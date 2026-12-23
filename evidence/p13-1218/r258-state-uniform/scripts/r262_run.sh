#!/usr/bin/env bash
set -euo pipefail
SESSION="${1:-1}"
if [ "$SESSION" != "1" ] && [ "$SESSION" != "2" ]; then
  echo "R262_SESSION_INVALID session=$SESSION" >&2
  exit 74
fi
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export R262_MODE=1
export R262_SESSION="$SESSION"
unset R260_MODE R261_MODE R259_MODE
export R255_RUN_ROOT="/var/tmp/r262-runs-20261223-s${SESSION}"
export R255_BANKED_FILE="$SCRIPT_DIR/../banked-board.json"
export R255_OPENING_LOG="/var/tmp/r262-opening-s${SESSION}.log"
export R258_EVAL_MODULE=r262_eval.py
export R258_SESSION_LABEL="R262-S${SESSION}"
export R262_R259_ANALYSIS="$SCRIPT_DIR/../r259-analysis.json"
export R262_R261_ANALYSIS="$SCRIPT_DIR/../r261-analysis.json"
unset R262_OTHER_ANALYSIS
if [ "$SESSION" = "2" ] && [ -f "$SCRIPT_DIR/../r262-session1-analysis.json" ]; then
  export R262_OTHER_ANALYSIS="$SCRIPT_DIR/../r262-session1-analysis.json"
fi
export TMPDIR=/var/tmp
export R255_CAP_S=450
unset R255_DRY_RUN_ONLY
LOG=/var/tmp/r262-launch.log
RECORD_TIP_FILE="$SCRIPT_DIR/../record-tip"
RECORD_MD5_FILE="$SCRIPT_DIR/../record-md5s"
if [ -e "$R255_RUN_ROOT" ]; then
  echo "R262_ALREADY_BANKED session=$SESSION root=$R255_RUN_ROOT" >> "$LOG"
  exit 76
fi
if ! flock -n /var/tmp/gpu.lock.1 -c 'true'; then
  echo "R262_LOCK_HELD session=$SESSION" >> "$LOG"
  exit 75
fi
if [ ! -f "$RECORD_TIP_FILE" ] || [ ! -f "$RECORD_MD5_FILE" ]; then
  echo "R262_RECORD_METADATA_MISSING session=$SESSION" >> "$LOG"
  exit 72
fi
RECORD_TIP="$(cat "$RECORD_TIP_FILE")"
printf 'R262-RECORD-TIP session=%s tip=%s\n' "$SESSION" "$RECORD_TIP" | tee -a "$LOG"
md5_status=0
while IFS='|' read -r file expected; do
  [ -z "$file" ] && continue
  runtime="$SCRIPT_DIR/$file"
  if [ ! -f "$runtime" ]; then
    printf 'R262-EXECUTED-MD5 session=%s file=%s runtime_md5=MISSING record_md5=%s match=false\n' "$SESSION" "$file" "$expected" | tee -a "$LOG"
    md5_status=1
    continue
  fi
  actual="$(md5sum "$runtime" | awk '{print $1}')"
  if [ "$actual" = "$expected" ]; then match=true; else match=false; md5_status=1; fi
  printf 'R262-EXECUTED-MD5 session=%s file=%s runtime_md5=%s record_md5=%s match=%s\n' "$SESSION" "$file" "$actual" "$expected" "$match" | tee -a "$LOG"
done < "$RECORD_MD5_FILE"
if [ "$md5_status" -ne 0 ]; then
  echo "R262-EXECUTED-MD5-ABORT session=$SESSION named_file_mismatch=YES" | tee -a "$LOG"
  exit 73
fi
python3 "$SCRIPT_DIR/r262_driver.py" 2>&1 | tee -a "$LOG"
