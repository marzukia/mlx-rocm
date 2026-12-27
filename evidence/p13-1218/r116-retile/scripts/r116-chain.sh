#!/bin/bash
set -u
export TMPDIR=/var/tmp
A=<HOME>/r116-attempt5
mkdir -p "$A"
log() { printf '%s\n' "$*" | tee -a "$A/session.log"; }
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
START_EPOCH=$(date +%s)
FAILED=0
finish() {
  rc=$?
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  done_epoch=$(date +%s)
  elapsed=$((done_epoch - START_EPOCH))
  {
    printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\n' "$START_ISO" "$START_EPOCH" "$done_iso" "$done_epoch"
    printf 'elapsed_s=%s\nfailed=%s\nrc=%s\n' "$elapsed" "$FAILED" "$rc"
  } >"$A/session.env"
  log "R116-SESSION-DONE iso=$done_iso epoch=$done_epoch elapsed_s=$elapsed failed=$FAILED rc=$rc"
}
trap finish EXIT
log "R116-CHAIN-START iso=$START_ISO epoch=$START_EPOCH build_cap=420 sequence=build,load-smoke,s1,s2,flag-off-timer"
bash <HOME>/r116-build.sh
rc=$?
if [ "$rc" -ne 0 ]; then FAILED=1; exit "$rc"; fi
exec 9>$HOME/gpu.lock.1
if ! flock -n 9; then FAILED=1; log "R116-LOAD-FAIL gpu.lock.1 held by another job"; exit 1; fi
PYROOT=$A/venv/lib/python3.14/site-packages
DEPS=$A/deps
PY=$A/venv/bin/python
export PYTHONPATH="$PYROOT:$DEPS" R70_REPO=<HOME>/r116-retile R116_MODEL=<HOME>/models/Phi-4-mini-instruct-q8full R116_EXPECTED_SO_MD5="$(cat "$A/wheel.so.md5")"
"$PY" <HOME>/r116-load-smoke.py
rc=$?
if [ "$rc" -ne 0 ]; then FAILED=1; log "R116-LOAD-FAIL rc=$rc"; exit "$rc"; fi
bash <HOME>/r116-run.sh
rc=$?
if [ "$rc" -ne 0 ]; then FAILED=1; fi
exit "$rc"
