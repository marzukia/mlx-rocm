#!/bin/bash
# B2 (cloudy G3 four-fetch ruling 12-18): every battery round also runs an
# in-session reference arm of the base build, so "below baseline" is
# MEASURED against the same session rather than asserted against a number
# from hours ago. The frozen reference anchor stays the denominator at the
# operator line - this adds a control, it does not move the bar. The
# cross-session drift class is struck from the root-cause line (C8, the
# 02:10Z precedent: the 8.6% gap killed the machine story; a 2.3% one does
# not get it back) - the in-session base arm is the measurement that
# replaces the assertion.
#
# R3 (cloudy audit t4098, 12-18): the control is made real. (1) the driver
# digest comparison lives INSIDE this script (abort on a mismatch, an empty
# md5, or the empty-input canary), so any caller is protected - the control
# is not a bare runner that trusts its arguments. (2) the harness
# entrypoint (run.py --campaign) invokes it, so every battery round carries
# the control (not an opt-in script). Until both exist, the record says
# "opt-in campaign script", never "every battery run carries the control".
#
# Usage: campaign.sh <out_dir> <test_venv> <test_driver> <base_venv> <base_driver> <face model_src>...
# For each face: the TEST arm, then the BASE arm, back-to-back (interleaved
# per face, minimal session drift between the pair). The per-run json + the
# binary stamps + the stream digests ride the self-locating repo driver by
# path (the H2 instrument: no /tmp instrument copies).
set -euo pipefail

# the empty-input md5 canary (a guard that matches this value on a driver
# path is comparing empty strings - a pass launderer; the value is named).
# The true md5 of empty input is d41d8cd98f00b204e9800998ecf8427e (32 hex,
# verified on the box 12-18 - quoted from the tool, never from memory).
EMPTY_MD5="d41d8cd98f00b204e9800998ecf8427e"

if [ "$#" -lt 5 ]; then
  echo "CAMPAIGN-ABORT usage: campaign.sh <out_dir> <test_venv> <test_driver> <base_venv> <base_driver> <face model_src>..." >&2
  exit 2
fi
OUT=$1; TVENV=$2; TDRIVER=$3; BVENV=$4; BDRIVER=$5
shift 5

# tripwire 1: no empty variable (a mangled write leaves these empty).
for v in OUT TVENV TDRIVER BVENV BDRIVER; do
  if [ -z "${!v}" ]; then
    echo "CAMPAIGN-ABORT empty variable: $v" >&2
    exit 1
  fi
done

# tripwire 2: the driver md5s (a missing path gives empty; an empty file
# gives the canary - both are a pass launderer).
TMD5=$(md5sum "$TDRIVER" 2>/dev/null | cut -d' ' -f1 || true)
BMD5=$(md5sum "$BDRIVER" 2>/dev/null | cut -d' ' -f1 || true)
if [ -z "$TMD5" ] || [ -z "$BMD5" ]; then
  echo "CAMPAIGN-ABORT a driver produced no md5 (a missing path): TMD5='$TMD5' BMD5='$BMD5'" >&2
  exit 1
fi
if [ "$TMD5" = "$EMPTY_MD5" ] || [ "$BMD5" = "$EMPTY_MD5" ]; then
  echo "CAMPAIGN-ABORT a driver md5 is the empty-input canary: TMD5=$TMD5 BMD5=$BMD5 (canary=$EMPTY_MD5)" >&2
  exit 1
fi
# condition 1 (R3): the test arm and the base arm run the SAME driver
# (only the venv may differ) - the digest comparison lives here, inside the
# control, so any caller is protected.
if [ "$TMD5" != "$BMD5" ]; then
  echo "CAMPAIGN-ABORT driver mismatch (condition 1): TDRIVER=$TDRIVER md5=$TMD5 vs BDRIVER=$BDRIVER md5=$BMD5" >&2
  exit 1
fi
echo "CAMPAIGN-DRIVER-IDENTICAL TDRIVER=$TDRIVER BDRIVER=$BDRIVER md5=$TMD5"

# tripwire 3: a computed log path must fall inside OUT.
logpath_ok() {
  [ -n "$OUT" ] || return 1
  case "$1" in
    "$OUT"/*) return 0 ;;
    *) return 1 ;;
  esac
}

mkdir -p "$OUT"
echo "CAMPAIGN-START $(date -u +%H:%M:%S)"
"$TVENV" -c "import importlib.metadata as m; print('CAMPAIGN-TEST-WHEEL', m.version('mlx'))"
"$BVENV" -c "import importlib.metadata as m; print('CAMPAIGN-BASE-WHEEL', m.version('mlx'))"
for spec in "$@"; do
  face=${spec%% *}; src=${spec#* }
  echo "CAMPAIGN-FACE-$face test $(date -u +%H:%M:%S)"
  LOG="$OUT/cmp-$face-test.log"
  logpath_ok "$LOG" || { echo "CAMPAIGN-ABORT log path outside OUT: $LOG" >&2; exit 1; }
  rc=0
  "$TVENV" "$TDRIVER" "$face" "$src" "$OUT" "cmp-$face-test" > "$LOG" 2>&1 || rc=$?
  echo "CAMPAIGN-FACE-RC $face-test rc=$rc"
  echo "CAMPAIGN-FACE-$face base $(date -u +%H:%M:%S)"
  LOG="$OUT/cmp-$face-base.log"
  logpath_ok "$LOG" || { echo "CAMPAIGN-ABORT log path outside OUT: $LOG" >&2; exit 1; }
  rc=0
  "$BVENV" "$BDRIVER" "$face" "$src" "$OUT" "cmp-$face-base" > "$LOG" 2>&1 || rc=$?
  echo "CAMPAIGN-FACE-RC $face-base rc=$rc"
done
echo "CAMPAIGN-DONE $(date -u +%H:%M:%S)"
