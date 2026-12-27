#!/bin/bash
set -u
A=<HOME>/r139-wall
mkdir -p "$A"
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
START_EPOCH=$(date +%s)
FAILED=0
finish() {
  rc=$?
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  done_epoch=$(date +%s)
  elapsed=$((done_epoch - START_EPOCH))
  md5=$(cat "$A/wheel.so.md5" 2>/dev/null || printf 'UNAVAILABLE')
  {
    printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\n' "$START_ISO" "$START_EPOCH" "$done_iso" "$done_epoch"
    printf 'elapsed_s=%s\nfailed=%s\nrc=%s\nwheel_md5=%s\ngpu_used=true\nbuild=false\npaired_sessions=s1,s2\nbar_min_delta_ms=6\n' "$elapsed" "$FAILED" "$rc" "$md5"
  } >"$A/session.env"
  printf 'R139-WALL-SESSION-DONE iso=%s epoch=%s elapsed_s=%s failed=%s rc=%s\n' "$done_iso" "$done_epoch" "$elapsed" "$FAILED" "$rc" | tee -a "$A/session.log"
}
trap finish EXIT
log() { printf '%s\n' "$*" | tee -a "$A/session.log"; }
log "R139-WALL-SESSION-START iso=$START_ISO epoch=$START_EPOCH sessions=s1,s2 bar_min_delta_ms=6"
exec 9>$HOME/gpu.lock.1
if ! flock -n 9; then FAILED=1; log 'R139-WALL-ABORT gpu.lock.1 held'; exit 1; fi
printf 'r139-wall\n' >&9
export R121_UNPROFILED_ONLY=1
bash <HOME>/r139-run.sh
rc=$?
if [ "$rc" -ne 0 ]; then FAILED=1; fi
exit "$rc"
