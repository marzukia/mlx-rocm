#!/bin/bash
# ARM D detached watcher (cloudy W4 ruling finding 2, 12-18): poll for
# EBAR-DONE in /tmp/ebar/ebar.out (5s ticks, 6h cap), then exec
# ebar_d_run.sh. Loud start / trigger / expired lines, no silent exit.
# The exec keeps this PID for the whole ARM D run.
echo "EBAR-D-WATCHER-START $(date -u +%H:%M:%S) pid=$$"
i=0
while [ $i -lt 4320 ]; do
  if grep -q "EBAR-DONE" /tmp/ebar/ebar.out 2>/dev/null; then
    echo "EBAR-D-WATCHER-TRIGGER $(date -u +%H:%M:%S) (after $((i*5))s wait)"
    exec /tmp/ebar_d/ebar_d_run.sh
  fi
  i=$((i+1))
  sleep 5
done
echo "EBAR-D-WATCHER-EXPIRED $(date -u +%H:%M:%S) - EBAR-DONE never appeared"
exit 1
