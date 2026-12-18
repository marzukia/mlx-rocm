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
# Usage: campaign.sh <out_dir> <test_venv> <test_driver> <base_venv> <base_driver> <face model_src>...
# For each face: the TEST arm, then the BASE arm, back-to-back (interleaved
# per face, minimal session drift between the pair). The per-run json + the
# binary stamps + the stream digests ride the self-locating repo driver by
# path (the H2 instrument: no /tmp instrument copies).
set -u
OUT=$1; TVENV=$2; TDRIVER=$3; BVENV=$4; BDRIVER=$5
shift 5
mkdir -p "$OUT"
echo "CAMPAIGN-START $(date -u +%H:%M:%S)"
"$TVENV" -c "import importlib.metadata as m; print('CAMPAIGN-TEST-WHEEL', m.version('mlx'))"
"$BVENV" -c "import importlib.metadata as m; print('CAMPAIGN-BASE-WHEEL', m.version('mlx'))"
for spec in "$@"; do
  face=${spec%% *}; src=${spec#* }
  echo "CAMPAIGN-FACE-$face test $(date -u +%H:%M:%S)"
  "$TVENV" "$TDRIVER" "$face" "$src" "$OUT" "cmp-$face-test" > "$OUT/cmp-$face-test.log" 2>&1
  echo "CAMPAIGN-FACE-RC $face-test rc=$?"
  echo "CAMPAIGN-FACE-$face base $(date -u +%H:%M:%S)"
  "$BVENV" "$BDRIVER" "$face" "$src" "$OUT" "cmp-$face-base" > "$OUT/cmp-$face-base.log" 2>&1
  echo "CAMPAIGN-FACE-RC $face-base rc=$?"
done
echo "CAMPAIGN-DONE $(date -u +%H:%M:%S)"
