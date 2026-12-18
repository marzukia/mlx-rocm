#!/bin/bash
# P1 (cloudy 12-18 09:20Z priority re-point, the op milestone "min 80% pp
# across all models"): the phi4 prefill dequant share + the library-chained
# ceiling, at the battery's own prefill wall (the db23de31 base build, the
# c2b venv, the A2 instrument on). One process, two profile runs (the
# prefill phase table + the per-class component probe), the w3decode/w2gemm
# discipline: functional measurement, all medians of 3 clean runs, no
# profiler. nohup so a dropped ssh cannot stall it (the M1 lesson).
set -u
VENV=${VENV-$HOME/.venvs/mlx-rocm-c2b/bin/python}
SCRIPT=${SCRIPT-/tmp/p1/p1_profile.py}
OUT=${OUT-/tmp/p1}
[ -n "$VENV" ] || { echo "P1-ABORT VENV empty"; exit 1; }
[ -n "$SCRIPT" ] || { echo "P1-ABORT SCRIPT empty"; exit 1; }
[ -n "$OUT" ] || { echo "P1-ABORT OUT empty"; exit 1; }
mkdir -p "$OUT"
cd /home/andryo/mlx-rocm
echo "P1-START $(date -u +%H:%M:%S) script_md5=$(md5sum "$SCRIPT" | cut -d" " -f1)"
"$VENV" -c "import importlib.metadata as m; print('P1-BASEWHEEL', m.version('mlx'))"
"$VENV" "$SCRIPT" > "$OUT/p1.out" 2>&1
echo "P1-RC rc=$?"
echo "P1-DONE $(date -u +%H:%M:%S)"
