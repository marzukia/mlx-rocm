#!/bin/bash
# A1 (cloudy code-read ruling 12-18 t4097, order A1): 3 arms x 10 fresh
# processes on the flipping face (llama32-3b), zero build (the current
# 38d408df wheel, the live checkout, the repo driver by path). Licensed
# single-variable work: remove one path at a time and ask whether the flip
# class moves. A null on all three = the pin/pipe paths are not the lever;
# candidate 1 is demoted to the silent-workspace-failure sub-path only.
set -u
VENV=$HOME/.venvs/mlx-rocm/bin/python
DRIVER=$HOME/mlx-rocm/harness/battery_driver.py
mkdir -p /tmp/a1
echo "A1-START $(date -u +%H:%M:%S)"
$VENV -c "import importlib.metadata as m; print(\"A1-WHEEL\", m.version(\"mlx\"))"
for arm in "default:" "pin0:MLX_ROCM_DEQUANT_F32_PIN=0" "nopipe:MLX_HIPBLASLT_NO_PIPE_CACHE=1"; do
  name=${arm%%:*}; envvar=${arm#*:}
  echo "A1-ARM-$name $(date -u +%H:%M:%S)"
  for k in 1 2 3 4 5 6 7 8 9 10; do
    echo "A1-RUN-$name-$k $(date -u +%H:%M:%S)"
    if [ -n "$envvar" ]; then
      env "$envvar" $VENV $DRIVER llama32-3b mlx-community/Llama-3.2-3B-Instruct-4bit /tmp/a1 a1-$name-$k > /tmp/a1/a1-$name-$k.log 2>&1
    else
      $VENV $DRIVER llama32-3b mlx-community/Llama-3.2-3B-Instruct-4bit /tmp/a1 a1-$name-$k > /tmp/a1/a1-$name-$k.log 2>&1
    fi
    echo "A1-RUN-RC $name-$k rc=$?"
  done
done
echo "A1-DONE $(date -u +%H:%M:%S)"
