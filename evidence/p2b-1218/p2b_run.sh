#!/bin/bash
# P2B (the branch-(b) hunt, 12-18): the reconstruction with the BATTERY'S
# exact pre-gate2 sequence (the 2x512 streams + the gate1 (the finite_probe
# + the 2x512 identity runs) + the 8x8-decode warmup), then the gate2 region
# (identity_run(..., 1), the med3). The pre-registered read: ~173 (within
# ~5 ms of the P2's 173.1) = the battery protocol's warmup is the cause
# (a named mechanism, not 'state'); ~149 = the delta is elsewhere (the next
# candidates: the gate1's pin comparison, the driver's overhead). One run,
# the db23de31 build (the c2b venv), nohup so a dropped ssh cannot stall it.
set -u
VENV=${VENV-$HOME/.venvs/mlx-rocm-c2b/bin/python}
SCRIPT=${SCRIPT-/tmp/p2b/p2b_profile.py}
OUT=${OUT-/tmp/p2b}
[ -n "$VENV" ] || { echo "P2B-ABORT VENV empty"; exit 1; }
[ -n "$SCRIPT" ] || { echo "P2B-ABORT SCRIPT empty"; exit 1; }
[ -n "$OUT" ] || { echo "P2B-ABORT OUT empty"; exit 1; }
mkdir -p "$OUT"
cd /home/andryo/mlx-rocm
echo "P2B-START $(date -u +%H:%M:%S) script_md5=$(md5sum "$SCRIPT" | cut -d" " -f1)"
"$VENV" -c "import importlib.metadata as m; print('P2B-BASEWHEEL', m.version('mlx'))"
"$VENV" "$SCRIPT" > "$OUT/p2b.out" 2>&1
echo "P2B-RC rc=$?"
echo "P2B-DONE $(date -u +%H:%M:%S)"
