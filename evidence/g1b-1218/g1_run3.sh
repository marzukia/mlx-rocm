#!/bin/bash
# G1b (cloudy G1 ruling 12-18): 11 more fresh-process runs on the current
# build (n>=18 total process-level runs), one fresh process + fresh load
# per invocation, the per-run json cp fix.
set -u
VENV=$HOME/.venvs/mlx-rocm/bin/python
mkdir -p /tmp/g1
cd $HOME/mlx-rocm
echo "G1B-START $(date -u +%H:%M:%S)"
$VENV -c "import importlib.metadata as m; print('G1B-WHEEL', m.version('mlx'))"
for i in 7 8 9 10 11 12 13 14 15 16 17; do
  echo "G1B-RUN-$i $(date -u +%H:%M:%S)"
  $VENV /tmp/g1/g1_driver.py llama32-3b mlx-community/Llama-3.2-3B-Instruct-4bit > /tmp/g1/g1-llama32-$i.log 2>&1
  rc=$?
  cp /tmp/g1/llama32-3b.json /tmp/g1/g1-llama32-$i.json 2>/dev/null
  echo "G1B-RUN-RC $i rc=$rc"
done
echo "G1B-DONE $(date -u +%H:%M:%S)"
