#!/bin/bash
# P1B (cloudy P0 acceptance, 12-18): instrument the battery's own gate2 region
# from the inside (the 173.8 ms decomposed piece by piece: the prefill chunk,
# the 1-token step, the first decode step enqueued, the sync tail, the
# async-eval residue). One process, the same build (db23de31, the c2b venv),
# the same warmup as a normal battery run (the gate1 2x512 identity runs +
# the 8 warmups), printed per measure into the run's own log (C15). nohup so
# a dropped ssh cannot stall it.
set -u
VENV=${VENV-$HOME/.venvs/mlx-rocm-c2b/bin/python}
SCRIPT=${SCRIPT-/tmp/p1b/p1b_profile.py}
OUT=${OUT-/tmp/p1b}
[ -n "$VENV" ] || { echo "P1B-ABORT VENV empty"; exit 1; }
[ -n "$SCRIPT" ] || { echo "P1B-ABORT SCRIPT empty"; exit 1; }
[ -n "$OUT" ] || { echo "P1B-ABORT OUT empty"; exit 1; }
mkdir -p "$OUT"
cd /home/andryo/mlx-rocm
echo "P1B-START $(date -u +%H:%M:%S) script_md5=$(md5sum "$SCRIPT" | cut -d" " -f1)"
"$VENV" -c "import importlib.metadata as m; print('P1B-BASEWHEEL', m.version('mlx'))"
"$VENV" "$SCRIPT" > "$OUT/p1b.out" 2>&1
echo "P1B-RC rc=$?"
echo "P1B-DONE $(date -u +%H:%M:%S)"
