#!/bin/sh
set -eu
if [ "$#" -ne 2 ]; then
  echo "usage: run-r178.sh REPO_ROOT OUT_DIR" >&2
  exit 2
fi
REPO_ROOT=$1
OUT_DIR=$2
DRIVER=/tmp/r178_analysis.py
DRIVER_REL=evidence/p13-1218/r178-20261222/scripts/r178_analysis.py
mkdir -p "$OUT_DIR/logs"
DRIVER_MD5=$(md5sum "$DRIVER" | awk '{print $1}')
TIP_MD5=$(git -C "$REPO_ROOT" show "HEAD:$DRIVER_REL" | md5sum | awk '{print $1}')
if [ "$DRIVER_MD5" != "$TIP_MD5" ]; then
  echo "driver/branch-tip mismatch: $DRIVER_MD5 != $TIP_MD5" >&2
  exit 1
fi
python3 "$DRIVER" >"$OUT_DIR/logs/driver.raw.stdout"
python3 "$OUT_DIR/scripts/r178_stream_audit.py" "$REPO_ROOT" "$OUT_DIR" "$OUT_DIR/logs/driver.raw.stdout"
python3 "$OUT_DIR/scripts/r178_report.py" "$OUT_DIR"
