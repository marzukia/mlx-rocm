#!/bin/bash
# G1 (cloudy E1-E3 ruling 12-18, first, no build): llama32 on the CURRENT
# build (the 38d408df rebuild, no source change) via the BATTERY driver,
# ONE FRESH PROCESS + FRESH LOAD PER INVOCATION, 6 runs; the stream sha256
# + the cache counters per invocation; the cross-process flip count is the
# report (the only instrument that can see the defect).
set -u
VENV=$HOME/.venvs/mlx-rocm/bin/python
mkdir -p /tmp/g1
cd $HOME/mlx-rocm
echo "G1-START $(date -u +%H:%M:%S)"
$VENV -c "import importlib.metadata as m; print('G1-WHEEL', m.version('mlx'))"
sed 's|/tmp/ebar|/tmp/g1|g' /tmp/ebar/ebar_driver.py > /tmp/g1/g1_driver.py
for i in 1 2 3 4 5 6; do
  echo "G1-RUN-$i $(date -u +%H:%M:%S)"
  $VENV /tmp/g1/g1_driver.py llama32-3b mlx-community/Llama-3.2-3B-Instruct-4bit > /tmp/g1/g1-llama32-$i.log 2>&1
  echo "G1-RUN-RC $i rc=$?"
done
echo "G1-DONE $(date -u +%H:%M:%S)"
