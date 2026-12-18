#!/bin/bash
# Neutrality gate v2 (12-18): the fixed-stamp driver (the libmlx.so __path__
# lookup) must reproduce the banked current-build digest on 2 fresh runs.
set -u
VENV=$HOME/.venvs/mlx-rocm/bin/python
DRIVER=$HOME/mlx-rocm/harness/battery_driver.py
mkdir -p /tmp/neutrality
echo "NEUTRALITY2-START $(date -u +%H:%M:%S)"
for i in 1 2; do
  echo "NEUTRALITY2-RUN-$i $(date -u +%H:%M:%S)"
  $VENV $DRIVER llama32-3b mlx-community/Llama-3.2-3B-Instruct-4bit /tmp/neutrality n2-$i > /tmp/neutrality/n2-$i.log 2>&1
  echo "NEUTRALITY2-RUN-RC $i rc=$?"
done
echo "NEUTRALITY2-DONE $(date -u +%H:%M:%S)"
