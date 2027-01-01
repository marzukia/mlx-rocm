#!/bin/bash
# Preflight only: this script never launches the measurement battery.
set -euo pipefail
DEVIATION_RECORDED=${DEVIATION_RECORDED:-0}
if [ "$DEVIATION_RECORDED" != "1" ]; then
  echo "R4956-HOLD operator deviation for cancelled run 4956 is not recorded"
  exit 2
fi
exec 9>/var/tmp/gpu.lock.1
if ! flock -n 9; then
  echo "R4956-HOLD GPU lock is held"
  exit 4
fi
echo "R4956-PREFLIGHT deviation=recorded gpu_lock=free battery=not-launched"
