#!/bin/bash
# P3 (cloudy t4105, 12-18): instrument INSIDE THE REAL DRIVER PROCESS.
# The repo driver copy by path (H2: no /tmp instrument copies - the repo
# file at the current commit is the instrument; the launcher only wraps
# it). The call order is byte-identical to the driver (the same streams,
# the same gate1 (set_pin=False), the same 1x8 warmup, the same
# identity_run(..., 1) region, the same identity_run(..., 512) full runs -
# the alternation kept exactly as the driver does it). One run, phi4,
# ~1 min, the db23de31 build (the c2b venv), nohup so a dropped ssh
# cannot stall it. The pre-registered read (cloudy, written before the
# run, no third branch): (a) the in-driver region lands ~173 and the
# pieces sum to it -> the 25 ms is inside the driver's own region and the
# piece carrying >10 ms is the named defect and the top software target;
# (b) the in-driver region lands ~150 with instrumentation on while the
# uninstrumented driver prints ~173 -> the instrumentation perturbs the
# number (the observer class), the 25 ms lives in what the timing calls
# disturb (the async-eval backlog is the named candidate), and that is
# the defect in our path.
set -u
VENV=${VENV-$HOME/.venvs/mlx-rocm-c2b/bin/python}
SCRIPT=${SCRIPT-$HOME/mlx-rocm/harness/p3_gate2_instrumented.py}
OUT=${OUT-/tmp/p3}
[ -n "$VENV" ] || { echo "P3-ABORT VENV empty"; exit 1; }
[ -n "$SCRIPT" ] || { echo "P3-ABORT SCRIPT empty"; exit 1; }
[ -n "$OUT" ] || { echo "P3-ABORT OUT empty"; exit 1; }
mkdir -p "$OUT"
cd "$HOME/mlx-rocm"
echo "P3-START $(date -u +%H:%M:%S) script_md5=$(md5sum "$SCRIPT" | cut -d" " -f1)"
"$VENV" -c "import importlib.metadata as m; print('P3-BASEWHEEL', m.version('mlx'))"
"$VENV" "$SCRIPT" > "$OUT/p3.out" 2>&1
echo "P3-RC rc=$?"
echo "P3-DONE $(date -u +%H:%M:%S)"
