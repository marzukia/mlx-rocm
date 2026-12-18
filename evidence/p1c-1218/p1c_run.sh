#!/bin/bash
# P1C (the defect hunt, the P1B remainder branch, 12-18): the per-component
# measurement of the Python machinery inside the battery's gate2 region
# (the make_prompt_cache setup, the mx.stream context, the mx.clear_cache,
# the two mx.async_eval calls, the int() conversion - the ablation deltas).
# One process, the db23de31 build (the c2b venv), the same warmup as a
# normal battery run (the P1CONF phase-B sequence), printed per measure into
# the run's own log (C15). nohup so a dropped ssh cannot stall it.
set -u
VENV=${VENV-$HOME/.venvs/mlx-rocm-c2b/bin/python}
SCRIPT=${SCRIPT-/tmp/p1c/p1c_profile.py}
OUT=${OUT-/tmp/p1c}
[ -n "$VENV" ] || { echo "P1C-ABORT VENV empty"; exit 1; }
[ -n "$SCRIPT" ] || { echo "P1C-ABORT SCRIPT empty"; exit 1; }
[ -n "$OUT" ] || { echo "P1C-ABORT OUT empty"; exit 1; }
mkdir -p "$OUT"
cd /home/andryo/mlx-rocm
echo "P1C-START $(date -u +%H:%M:%S) script_md5=$(md5sum "$SCRIPT" | cut -d" " -f1)"
"$VENV" -c "import importlib.metadata as m; print('P1C-BASEWHEEL', m.version('mlx'))"
"$VENV" "$SCRIPT" > "$OUT/p1c.out" 2>&1
echo "P1C-RC rc=$?"
echo "P1C-DONE $(date -u +%H:%M:%S)"
