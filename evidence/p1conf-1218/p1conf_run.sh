#!/bin/bash
# P1-CONF (cloudy R2(a) confirmation, 12-18): the 30 ms state-offset question.
# One process, two phases (the profile warmup vs the battery-exact warmup
# sequence), the clock_sample recorded in each phase. The db23de31 base build
# (the c2b venv, the A2 instrument on). nohup so a dropped ssh cannot stall it.
set -u
VENV=${VENV-$HOME/.venvs/mlx-rocm-c2b/bin/python}
SCRIPT=${SCRIPT-/tmp/p1conf/p1conf_profile.py}
OUT=${OUT-/tmp/p1conf}
[ -n "$VENV" ] || { echo "P1CONF-ABORT VENV empty"; exit 1; }
[ -n "$SCRIPT" ] || { echo "P1CONF-ABORT SCRIPT empty"; exit 1; }
[ -n "$OUT" ] || { echo "P1CONF-ABORT OUT empty"; exit 1; }
mkdir -p "$OUT"
cd /home/andryo/mlx-rocm
echo "P1CONF-START $(date -u +%H:%M:%S) script_md5=$(md5sum "$SCRIPT" | cut -d" " -f1)"
"$VENV" -c "import importlib.metadata as m; print('P1CONF-BASEWHEEL', m.version('mlx'))"
"$VENV" "$SCRIPT" > "$OUT/p1conf.out" 2>&1
echo "P1CONF-RC rc=$?"
echo "P1CONF-DONE $(date -u +%H:%M:%S)"
