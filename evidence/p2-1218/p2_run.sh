#!/bin/bash
# P2 (cloudy reorder 12-18): run the UNMODIFIED battery on phi4 in this
# session, read the battery's own json prefill number. The pre-registered
# branches: (a) the battery now prints ~149 -> the M2 numbers (the 7-face
# board, the operator's chart) are a stale or polluted state -> the board
# must be re-measured on the current build (7 faces, ~10 min) before ANY
# milestone claim for ANY face; (b) the battery still prints ~174 -> the
# instrumented reconstruction is missing ~25 ms, the 13.6 ms remainder is
# the reconstruction's machinery and NOT the battery's, and the hunt becomes
# "what does the real run do that the reconstruction does not". No third
# reading, no "state" as an answer. One run, the db23de31 build (the c2b
# venv, the A2 instrument on), the repo driver by path (the lane-box tree, the
# current commit), nohup so a dropped ssh cannot stall it.
set -u
VENV=${VENV-$HOME/.venvs/mlx-rocm-c2b/bin/python}
DRIVER=${DRIVER-$HOME/mlx-rocm/harness/battery_driver.py}
OUT=${OUT-/tmp/p2}
[ -n "$VENV" ] || { echo "P2-ABORT VENV empty"; exit 1; }
[ -n "$DRIVER" ] || { echo "P2-ABORT DRIVER empty"; exit 1; }
[ -n "$OUT" ] || { echo "P2-ABORT OUT empty"; exit 1; }
mkdir -p "$OUT"
cd "$HOME/mlx-rocm"
echo "P2-START $(date -u +%H:%M:%S) driver_md5=$(md5sum "$DRIVER" | cut -d" " -f1)"
"$VENV" -c "import importlib.metadata as m; print('P2-BASEWHEEL', m.version('mlx'))"
"$VENV" "$DRIVER" phi4-mini models/Phi-4-mini-instruct-q8full "$OUT" p2-phi4-mini-1 > "$OUT/p2-phi4-mini-1.log" 2>&1
echo "P2-RC rc=$?"
echo "P2-DONE $(date -u +%H:%M:%S)"
