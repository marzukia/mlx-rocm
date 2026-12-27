#!/bin/bash
# M1 (cloudy C2b ruling 12-18, RULING 3 method): 2 faces (mistral-7b = the only
# measured cost at -1.83%; llama31-8b = the withdrawn scoping claim) x 2 arms
# x 5 runs, the arm order ROTATED per round (odd rounds base-first, even rounds
# g3-first) - never arm-first-fixed. M2: the per-run line carries the round, the
# arm, the arm position (pos1 = first in the round, the warm-up slot), and the
# timestamp, so the ordering effect is visible per run.
#   arm base = the C2b build db23de31 (38d408df + the A2 log, NO G3 flag)
#   arm g3   = the C2 build 57b45be4 (G3 3692be56 + the A2 log, the scoping)
# one driver (the stamped repo driver by path, md5 24409117), the A2 instrument
# ON in every arm.
set -u
BVENV=${BVENV-$HOME/.venvs/mlx-rocm-c2b/bin/python}
G3VENV=${G3VENV-$HOME/.venvs/mlx-rocm-c2/bin/python}
DRIVER=${DRIVER-/tmp/a2/work/harness/battery_driver.py}
OUT=${OUT-/tmp/m1}
[ -n "$BVENV" ] || { echo "M1-ABORT BVENV empty"; exit 1; }
[ -n "$G3VENV" ] || { echo "M1-ABORT G3VENV empty"; exit 1; }
[ -n "$DRIVER" ] || { echo "M1-ABORT DRIVER empty"; exit 1; }
[ -n "$OUT" ] || { echo "M1-ABORT OUT empty"; exit 1; }
mkdir -p "$OUT"
cd /tmp/a2/work
echo "M1-START $(date -u +%H:%M:%S) driver_md5=$(md5sum "$DRIVER" | cut -d" " -f1)"
"$BVENV" -c "import importlib.metadata as m; print(\"M1-BASEWHEEL\", m.version(\"mlx\"))"
"$G3VENV" -c "import importlib.metadata as m; print(\"M1-G3WHEEL\", m.version(\"mlx\"))"
for spec in "mistral-7b mlx-community/Mistral-7B-Instruct-v0.3-4bit" "llama31-8b mlx-community/Llama-3.1-8B-Instruct-4bit"; do
  face=${spec%% *}; src=${spec#* }
  for k in 1 2 3 4 5; do
    if [ $((k % 2)) -eq 1 ]; then first=base; second=g3; else first=g3; second=base; fi
    if [ "$first" = "base" ]; then FENV=$BVENV; else FENV=$G3VENV; fi
    echo "M1-FACE-$face round=$k arm=$first pos=1 $(date -u +%H:%M:%S)"
    "$FENV" "$DRIVER" "$face" "$src" "$OUT" "m1-$face-$k-$first" > "$OUT/m1-$face-$k-$first.log" 2>&1
    echo "M1-RC $face-$k-$first rc=$?"
    if [ "$second" = "base" ]; then SENV=$BVENV; else SENV=$G3VENV; fi
    echo "M1-FACE-$face round=$k arm=$second pos=2 $(date -u +%H:%M:%S)"
    "$SENV" "$DRIVER" "$face" "$src" "$OUT" "m1-$face-$k-$second" > "$OUT/m1-$face-$k-$second.log" 2>&1
    echo "M1-RC $face-$k-$second rc=$?"
  done
done
echo "M1-DONE $(date -u +%H:%M:%S)"
