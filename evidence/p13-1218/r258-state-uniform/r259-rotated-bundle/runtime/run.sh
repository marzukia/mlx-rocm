#!/usr/bin/env bash
set -e
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export R259_MODE=1
export R255_RUN_ROOT=/var/tmp/r259-runs-20261223
export R255_BANKED_FILE="$SCRIPT_DIR/../banked-board.json"
export R255_OPENING_LOG=/var/tmp/r259-opening.log
export R258_EVAL_MODULE=r259_eval.py
export R258_SESSION_LABEL=R259
export TMPDIR=/var/tmp
unset R255_DRY_RUN_ONLY
LOG=/var/tmp/r259-launch.log
trap 'rc=$?; echo "R259_EXIT rc=$rc" >> "$LOG"' EXIT
trap 'echo "R259_ERR rc=$?" >> "$LOG"' ERR
if [ -e "$R255_RUN_ROOT" ]; then
  echo "R259_ALREADY_BANKED root=$R255_RUN_ROOT" >> "$LOG"
  exit 76
fi
if ! flock -n /var/tmp/gpu.lock.1 -c 'true'; then
  echo "R259_LOCK_HELD" >> "$LOG"
  exit 75
fi
python3 "$SCRIPT_DIR/r259_driver.py"
