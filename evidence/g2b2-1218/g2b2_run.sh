#!/bin/bash
# G2B2 (H1 relaunch, 12-18): the pre-barrier arm, n=10. The repo driver
# by path (H2: no /tmp instrument copies - the driver self-locates into
# the 08eb49e7 tree /tmp/g2/work); the per-run json + the per-run
# digest/stamp line ride the driver (H1 i + ii + iii).
set -u
VENV=$HOME/.venvs/mlx-rocm-g2/bin/python
DRIVER=/tmp/g2/work/harness/battery_driver.py
mkdir -p /tmp/g2b2
echo "G2B2-START $(date -u +%H:%M:%S)"
$VENV -c "import importlib.metadata as m; print(\"G2B2-WHEEL\", m.version(\"mlx\"))"
for i in 1 2 3 4 5 6 7 8 9 10; do
  echo "G2B2-RUN-$i $(date -u +%H:%M:%S)"
  $VENV $DRIVER llama32-3b mlx-community/Llama-3.2-3B-Instruct-4bit /tmp/g2b2 g2b-llama32-$i > /tmp/g2b2/g2b-llama32-$i.log 2>&1
  echo "G2B2-RUN-RC $i rc=$?"
done
echo "G2B2-DONE $(date -u +%H:%M:%S)"
