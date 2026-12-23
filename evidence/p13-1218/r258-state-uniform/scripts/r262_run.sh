#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export R262_MODE=1
unset R260_MODE R259_MODE R261_MODE
export R255_CAP_S=450
export R255_PHASE_CAP_S=90
export R258_EVAL_MODULE=r262_eval.py
export TMPDIR=/var/tmp
unset R255_DRY_RUN_ONLY
LOG=/var/tmp/r262-launch.log
RECORD_TIP_FILE="$SCRIPT_DIR/../record-tip"
RECORD_MD5_FILE="$SCRIPT_DIR/../record-md5s"
if [ -e /var/tmp/r262-runs-20261223-session1 ] || [ -e /var/tmp/r262-runs-20261223-session2 ]; then
  echo "R262_ALREADY_BANKED" >> "$LOG"
  exit 76
fi
if ! flock -n /var/tmp/gpu.lock.1 -c 'true'; then
  echo "R262_LOCK_HELD" >> "$LOG"
  exit 75
fi
if [ ! -f "$RECORD_TIP_FILE" ] || [ ! -f "$RECORD_MD5_FILE" ]; then
  echo "R262_RECORD_METADATA_MISSING" >> "$LOG"
  exit 72
fi

verify_md5() {
  local session="$1" file expected runtime actual match md5_status=0
  printf 'R262-RECORD-TIP session=%s %s\n' "$session" "$(cat "$RECORD_TIP_FILE")" | tee -a "$LOG"
  while IFS='|' read -r file expected; do
    [ -z "$file" ] && continue
    runtime="$SCRIPT_DIR/$file"
    if [ ! -f "$runtime" ]; then
      printf 'R262-EXECUTED-MD5 session=%s file=%s runtime_md5=MISSING record_md5=%s match=false\n' "$session" "$file" "$expected" | tee -a "$LOG"
      md5_status=1
      continue
    fi
    actual="$(md5sum "$runtime" | awk '{print $1}')"
    if [ "$actual" = "$expected" ]; then match=true; else match=false; md5_status=1; fi
    printf 'R262-EXECUTED-MD5 session=%s file=%s runtime_md5=%s record_md5=%s match=%s\n' "$session" "$file" "$actual" "$expected" "$match" | tee -a "$LOG"
  done < "$RECORD_MD5_FILE"
  if [ "$md5_status" -ne 0 ]; then
    echo "R262-EXECUTED-MD5-ABORT session=$session named_file_mismatch=YES" | tee -a "$LOG"
    return 73
  fi
}

run_session() (
  set -euo pipefail
  local session="$1"
  export R262_SESSION="$session"
  export R255_RUN_ROOT="/var/tmp/r262-runs-20261223-session${session}"
  export R258_SESSION_LABEL="R262-${session}"
  export R255_OPENING_LOG="/var/tmp/r262-opening-session${session}.log"
  export R255_BANKED_FILE="$SCRIPT_DIR/../banked-board.json"
  export R262_R259_ANALYSIS="$SCRIPT_DIR/../r259-analysis.json"
  export R262_R261_ANALYSIS="$SCRIPT_DIR/../r261-analysis.json"
  export R262_SESSION1_ROOT=/var/tmp/r262-runs-20261223-session1
  export R262_SESSION2_ROOT=/var/tmp/r262-runs-20261223-session2
  verify_md5 "$session"
  set +e
  python3 "$SCRIPT_DIR/r262_driver.py" 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  set -e
  printf 'R262-SESSION-RC session=%s rc=%s\n' "$session" "$rc" | tee -a "$LOG"
  exit "$rc"
)

set +e
run_session 1
rc1=$?
run_session 2
rc2=$?
set -e
printf 'R262-LAUNCH-COMPLETE rc1=%s rc2=%s\n' "$rc1" "$rc2" | tee -a "$LOG"
if [ "$rc1" -ne 0 ] || [ "$rc2" -ne 0 ]; then
  exit 1
fi
