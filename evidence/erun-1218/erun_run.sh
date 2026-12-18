#!/bin/bash
# E1-E3 session (cloudy ERROR-BAR+ARM-D ruling 12-18): one session, no
# code, no GPU double-booking. E1: llama32 determinism (d0af30e, 10 x
# (id128+idfull), distinct stream hashes + words-check state per run;
# acceptance 10/10 bit-identical AND matching the pin, else UNJUDGED).
# E2: fa1459c llama32 x3 streams (build-specific or universal). E3: the
# cost mechanism - the battery driver llama31 with the cache off
# (MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES=0) x2 on d0af30e: ~3415 = the 8
# GiB default's churn carries the tax (the default must scope by working
# set); ~3167 = the code path carries the tax. The d0af30e wheel is
# restored at exit.
set -u
VENV=$HOME/.venvs/mlx-rocm/bin/python
UV=$HOME/.local/bin/uv
WHL_FA=$HOME/.cache/uv/sdists-v11/path/4b26a2181cdae033/rIqmJKZjGlNt-7xZ/mlx-0.32.3.dev20261217+fa1459ca-cp314-cp314-linux_x86_64.whl
WHL_D0=$HOME/.cache/uv/sdists-v11/path/4b26a2181cdae033/YArrvMEsbBWw6OcG/mlx-0.32.3.dev20261217+d0af30e4-cp314-cp314-linux_x86_64.whl
mkdir -p /tmp/erun
cd $HOME/mlx-rocm
echo "ERUN-START $(date -u +%H:%M:%S)"
$VENV -c "import importlib.metadata as m; print('ERUN-WHEEL', m.version('mlx'))"
md5sum $WHL_FA $WHL_D0 | sed 's|$HOME/.cache/uv/sdists-v11/path/4b26a2181cdae033/||' >> /tmp/erun/wheel-md5.txt

# E1: the llama32 determinism, d0af30e (one process, 10 x both rungs)
echo "ERUN-E1 $(date -u +%H:%M:%S)"
$VENV /tmp/erun/erun_e1.py > /tmp/erun/e1.log 2>&1
echo "ERUN-E1-RC rc=$?"

# E2: fa1459c llama32 x3 (the wheel swap is the no-code part)
$UV pip install --python $VENV --force-reinstall $WHL_FA
$VENV -c "import importlib.metadata as m; print('ERUN-WHEEL-FA', m.version('mlx'))"
echo "ERUN-E2 $(date -u +%H:%M:%S)"
$VENV /tmp/erun/erun_e2.py > /tmp/erun/e2.log 2>&1
echo "ERUN-E2-RC rc=$?"

# E3: the cost mechanism, d0af30e, the battery driver llama31 with the
# cache off x2 (a driver copy with the out dir swapped - no clobber of
# the banked ebar jsons)
$UV pip install --python $VENV --force-reinstall $WHL_D0
$VENV -c "import importlib.metadata as m; print('ERUN-WHEEL-D0', m.version('mlx'))"
sed 's|/tmp/ebar|/tmp/erun|g' /tmp/ebar/ebar_driver.py > /tmp/erun/erun_e3_driver.py
for i in 1 2; do
  echo "ERUN-E3-$i $(date -u +%H:%M:%S)"
  MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES=0 $VENV /tmp/erun/erun_e3_driver.py llama31-8b mlx-community/Llama-3.1-8B-Instruct-4bit > /tmp/erun/e3-llama31-$i.log 2>&1
  echo "ERUN-E3-RC $i rc=$?"
done
echo "ERUN-DONE $(date -u +%H:%M:%S)"
