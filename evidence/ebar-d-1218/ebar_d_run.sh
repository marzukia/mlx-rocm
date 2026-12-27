#!/bin/bash
# ARM D runner (cloudy W4 ruling 12-18): queued BEHIND the error-bar
# session, same session, no code, no GPU double-booking. Swaps to the
# fa1459c 11:49 build, runs gemma (id128 stream + s09) and nemotron (s09),
# restores the d0af30e working wheel at exit. The stream diff (the no-GPU
# part) runs in the record step against the stored pins + the d0af30e
# battery streams (banked).
set -u
VENV=$HOME/.venvs/mlx-rocm/bin/python
UV=$HOME/.local/bin/uv
WHL_FA=$HOME/.cache/uv/sdists-v11/path/4b26a2181cdae033/rIqmJKZjGlNt-7xZ/mlx-0.32.3.dev20261217+fa1459ca-cp314-cp314-linux_x86_64.whl
WHL_D0=$HOME/.cache/uv/sdists-v11/path/4b26a2181cdae033/YArrvMEsbBWw6OcG/mlx-0.32.3.dev20261217+d0af30e4-cp314-cp314-linux_x86_64.whl
mkdir -p /tmp/ebar_d
cd $HOME/mlx-rocm
echo "EBAR-D-START $(date -u +%H:%M:%S)"
md5sum $WHL_FA $WHL_D0 | sed 's|$HOME/.cache/uv/sdists-v11/path/4b26a2181cdae033/||' >> /tmp/ebar_d/wheel-md5.txt
# the error-bar session restored d0af30e; swap to fa1459c for arm D
$UV pip install --python $VENV --force-reinstall $WHL_FA
$VENV -c "import importlib.metadata as m; print('EBAR-D-WHEEL-FA', m.version('mlx'))"
$VENV /tmp/ebar_d/ebar_d_gemma.py > /tmp/ebar_d/gemma.log 2>&1
echo "EBAR-D-RC gemma rc=$?"
$VENV /tmp/ebar_d/ebar_d_nemotron.py > /tmp/ebar_d/nemotron.log 2>&1
echo "EBAR-D-RC nemotron rc=$?"
# restore the working wheel
$UV pip install --python $VENV --force-reinstall $WHL_D0
$VENV -c "import importlib.metadata as m; print('EBAR-D-WHEEL-RESTORED', m.version('mlx'))"
echo "EBAR-D-DONE $(date -u +%H:%M:%S)"
