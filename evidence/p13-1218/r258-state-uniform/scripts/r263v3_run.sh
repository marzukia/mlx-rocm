#!/usr/bin/env bash
set -e
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export R263V3_MODE=1
export R263V3_SESSION="${R263V3_SESSION:-1}"
unset R259_MODE R260_MODE R261_MODE R262_MODE R263_MODE
RECORD_REPO="$(cd -- "$SCRIPT_DIR/../../../.." && pwd)"
export R263V3_RECORD_REPO="${R263V3_RECORD_REPO:-$RECORD_REPO}"
export R263V3_RECORD_HEAD="${R263V3_RECORD_HEAD:-$(git -C "$R263V3_RECORD_REPO" rev-parse HEAD)}"
export R255_PROBE="$R263V3_RECORD_REPO/scripts/r263v3_probe.py"
export R255_RUN_ROOT="${R255_RUN_ROOT:-/var/tmp/r263v3-runs-20261223-s${R263V3_SESSION}}"
export R255_BANKED_FILE="$SCRIPT_DIR/../banked-board.json"
export R255_OPENING_LOG="${R255_OPENING_LOG:-/var/tmp/r263v3-opening-s${R263V3_SESSION}.log}"
export R258_EVAL_MODULE=r263v3_eval.py
export R258_SESSION_LABEL="R263V3-S${R263V3_SESSION}"
export R255_CAP_S=300
export R255_PHASE_CAP_S=90
export TMPDIR=/var/tmp
export R255_DRY_RUN_ONLY="${R255_DRY_RUN_ONLY:-0}"
export R263V3_DRY_WITNESS="${R263V3_DRY_WITNESS:-0}"
export R263V3_DRY_ALLOCATION_BYTES="${R263V3_DRY_ALLOCATION_BYTES:-117440512}"
LOG="${R263V3_LAUNCH_LOG:-/var/tmp/r263v3-launch-s${R263V3_SESSION}.log}"
if [ -e "$R255_RUN_ROOT" ]; then
  echo "R263V3_ALREADY_BANKED root=$R255_RUN_ROOT" >> "$LOG"
  exit 76
fi
if ! flock -n /var/tmp/gpu.lock.1 -c 'true'; then
  echo "R263V3_LOCK_HELD" >> "$LOG"
  exit 75
fi
LAUNCHER_LOG="${R255_RUN_ROOT}.launcher.log"
set +e
python3 "$SCRIPT_DIR/r263v3_driver.py" >"$LAUNCHER_LOG" 2>&1
rc=$?
set -e
if [ ! -d "$R255_RUN_ROOT" ]; then
  mkdir -p "$R255_RUN_ROOT"
fi
cp "$LAUNCHER_LOG" "$R255_RUN_ROOT/launcher.log"
cat "$LAUNCHER_LOG"
exit "$rc"
