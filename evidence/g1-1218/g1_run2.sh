#!/bin/bash
# G1 (re-run, the per-run json preserved): llama32 on the CURRENT build
# (the 38d408df rebuild, no source change) via the BATTERY driver, ONE
# FRESH PROCESS + FRESH LOAD PER INVOCATION, 6 runs; the per-run json is
# copied out after each run (the shared per-face output path clobber class).
set -u
VENV=$HOME/.venvs/mlx-rocm/bin/python
mkdir -p /tmp/g1
cd $HOME/mlx-rocm
echo "G1-START $(date -u +%H:%M:%S)"
$VENV -c "import importlib.metadata as m; print('G1-WHEEL', m.version('mlx'))"
for i in 1 2 3 4 5 6; do
  echo "G1-RUN-$i $(date -u +%H:%M:%S)"
  $VENV /tmp/g1/g1_driver.py llama32-3b mlx-community/Llama-3.2-3B-Instruct-4bit > /tmp/g1/g1-llama32-$i.log 2>&1
  rc=$?
  cp /tmp/g1/llama32-3b.json /tmp/g1/g1-llama32-$i.json 2>/dev/null
  echo "G1-RUN-RC $i rc=$rc"
done
echo "G1-DONE $(date -u +%H:%M:%S)"
