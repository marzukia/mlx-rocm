#!/usr/bin/env bash
set -e
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export R260_MODE=1
unset R259_MODE
export R255_RUN_ROOT=/var/tmp/r260-runs-20261223
export R255_BANKED_FILE="$SCRIPT_DIR/../banked-board.json"
export R255_OPENING_LOG=/var/tmp/r260-opening.log
export R258_EVAL_MODULE=r260_eval.py
export R258_SESSION_LABEL=R260
export TMPDIR=/var/tmp
unset R255_DRY_RUN_ONLY
LOG=/var/tmp/r260-launch.log
if [ -e "$R255_RUN_ROOT" ]; then
  echo "R260_ALREADY_BANKED root=$R255_RUN_ROOT" >> "$LOG"
  exit 76
fi
if ! flock -n /var/tmp/gpu.lock.1 -c 'true'; then
  echo "R260_LOCK_HELD" >> "$LOG"
  exit 75
fi
python3 "$SCRIPT_DIR/r258_driver.py"
