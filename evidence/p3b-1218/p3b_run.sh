#!/bin/bash
# P3b (cloudy t4105 ordered experiment, 12-18): the real driver, call
# order identical, plus ONE explicit full drain (evaluate/sync the
# pending stream work) immediately BEFORE each region measure, the
# drain's own wall printed per measure - the contamination amount,
# measured directly instead of inferred. The repo driver copy by path
# (H2: no /tmp instrument copies - the repo file at the current commit
# is the instrument). The pre-registered read (cloudy, written now, no
# third branch): (a) the region drops to ~151-156 and the drain wall
# lands ~11-22 ms -> the prefill number is contaminated by prior decode
# work: the harness is the defect, the board's prefill column is
# re-measured on the fixed protocol for ALL SEVEN faces before ANY
# milestone verdict for ANY face, and both the old and new numbers go to
# the operator (the fix must not silently flatter us); (b) the region
# stays ~173 with the drain explicit -> the backlog is not the cause,
# the 22 ms is inside the region itself, and P3's piece table carries
# the target. One run, phi4, ~1 min, the db23de31 build (the c2b venv),
# nohup so a dropped ssh cannot stall it.
set -u
VENV=${VENV-$HOME/.venvs/mlx-rocm-c2b/bin/python}
SCRIPT=${SCRIPT-$HOME/mlx-rocm/harness/p3b_gate2_drain.py}
OUT=${OUT-/tmp/p3b}
[ -n "$VENV" ] || { echo "P3B-ABORT VENV empty"; exit 1; }
[ -n "$SCRIPT" ] || { echo "P3B-ABORT SCRIPT empty"; exit 1; }
[ -n "$OUT" ] || { echo "P3B-ABORT OUT empty"; exit 1; }
mkdir -p "$OUT"
cd "$HOME/mlx-rocm"
echo "P3B-START $(date -u +%H:%M:%S) script_md5=$(md5sum "$SCRIPT" | cut -d" " -f1)"
"$VENV" -c "import importlib.metadata as m; print('P3B-BASEWHEEL', m.version('mlx'))"
"$VENV" "$SCRIPT" > "$OUT/p3b.out" 2>&1
echo "P3B-RC rc=$?"
echo "P3B-DONE $(date -u +%H:%M:%S)"
