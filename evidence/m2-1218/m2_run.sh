#!/bin/bash
# M2 (cloudy R5 breadth round, 12-18, fired FIRST - it owns the GPU): 3 faces
# (gemma-4-e4b, qwen35-4b, phi4-mini) x 2 arms x 5 rounds, rotated per round
# exactly as m1c (odd rounds base-first, even rounds g3-first), per-run files
# named by run + round + arm + pos. THE QUESTION: does the scoping change buy
# DECODE on the other faces (it did on llama31, +2.03% 5/5), and does the
# PREFILL cost appear on them too (it did on mistral, -2.71% 5/5)? Report both
# legs per face with the per-round gaps, the leg-specific F from this session,
# P measured (within-arm position means), never asserted. Streams must stay
# bit-identical per face or the determinism case reopens first.
#   arm base = the C2b build db23de31 (38d408df + the A2 log, NO G3 flag)
#   arm g3   = the C2 build 57b45be4 (G3 3692be56 + the A2 log, the scoping)
# one driver (the stamped repo driver by path, md5 24409117), the A2 instrument
# ON in every arm. n=30, ~30 min wall.
set -u
BVENV=${BVENV-$HOME/.venvs/mlx-rocm-c2b/bin/python}
G3VENV=${G3VENV-$HOME/.venvs/mlx-rocm-c2/bin/python}
DRIVER=${DRIVER-/tmp/a2/work/harness/battery_driver.py}
OUT=${OUT-/tmp/m2}
[ -n "$BVENV" ] || { echo "M2-ABORT BVENV empty"; exit 1; }
[ -n "$G3VENV" ] || { echo "M2-ABORT G3VENV empty"; exit 1; }
[ -n "$DRIVER" ] || { echo "M2-ABORT DRIVER empty"; exit 1; }
[ -n "$OUT" ] || { echo "M2-ABORT OUT empty"; exit 1; }
mkdir -p "$OUT"
cd /tmp/a2/work
echo "M2-START $(date -u +%H:%M:%S) driver_md5=$(md5sum "$DRIVER" | cut -d" " -f1)"
"$BVENV" -c "import importlib.metadata as m; print(\"M2-BASEWHEEL\", m.version(\"mlx\"))"
"$G3VENV" -c "import importlib.metadata as m; print(\"M2-G3WHEEL\", m.version(\"mlx\"))"
run_arm() { # $1=face $2=src $3=round $4=arm $5=pos
  face=$1; src=$2; k=$3; arm=$4; pos=$5
  if [ "$arm" = "base" ]; then ENVV=$BVENV; else ENVV=$G3VENV; fi
  echo "M2-FACE-$face round=$k arm=$arm pos=$pos $(date -u +%H:%M:%S)"
  "$ENVV" "$DRIVER" "$face" "$src" "$OUT" "m2-$face-$k-$arm-p$pos" > "$OUT/m2-$face-$k-$arm-p$pos.log" 2>&1
  echo "M2-RC $face-$k-$arm-p$pos rc=$?"
}
for spec in "gemma-4-e4b models/gemma-4-e4b-it-4bit" "qwen35-4b models/Qwen3.5-4B-4bit" "phi4-mini models/Phi-4-mini-instruct-q8full"; do
  face=${spec%% *}; src=${spec#* }
  for k in 1 2 3 4 5; do
    if [ $((k % 2)) -eq 1 ]; then
      run_arm "$face" "$src" "$k" base 1
      run_arm "$face" "$src" "$k" g3 2
    else
      run_arm "$face" "$src" "$k" g3 1
      run_arm "$face" "$src" "$k" base 2
    fi
  done
done
echo "M2-DONE $(date -u +%H:%M:%S)"
