#!/bin/bash
# Dry test for the bounded VRAM teardown poller; no GPU is used.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
echo 1000 > "$TMP/total"
BAD_LOG="$TMP/bad.log"
GOOD_LOG="$TMP/good.log"
POLL_MAX=1 POLL_INTERVAL=0 VRAM_USED_SEQUENCE=100,90 \
    python3 "$HERE/r23_vram_poll.py" "$TMP/total" "$TMP/unused" bad 900 > "$BAD_LOG" 2>&1
bad_rc=$?
POLL_MAX=3 POLL_INTERVAL=0 VRAM_USED_SEQUENCE=100,90,90 \
    python3 "$HERE/r23_vram_poll.py" "$TMP/total" "$TMP/unused" good 900 > "$GOOD_LOG" 2>&1
good_rc=$?
cat "$BAD_LOG" "$GOOD_LOG"
if [ "$bad_rc" -ne 1 ] || [ "$good_rc" -ne 0 ]; then
    echo "R23-VRAM-POLL-TEST FAIL bad_rc=$bad_rc good_rc=$good_rc"
    exit 1
fi
if ! grep -q 'phase=bad .*samples=1 .*settled=0' "$BAD_LOG"; then
    echo "R23-VRAM-POLL-TEST FAIL bad case did not fail with one sample"
    exit 1
fi
if ! grep -q 'phase=good .*samples=3 .*settled=1' "$GOOD_LOG"; then
    echo "R23-VRAM-POLL-TEST FAIL bounded case did not settle at sample 3"
    exit 1
fi
echo "R23-VRAM-POLL-TEST PASS bad_rc=$bad_rc good_rc=$good_rc"
