#!/bin/bash
# P13.2 (cloudy P12 ruling, the decisive one): the capture wheel build.
# The tree is at the wiring commit (the python/src/rocm.cpp bindings:
# the decode_arena_* / the decode_capture_* / the set_graph_decode_mode
# - the C++ side is inert unless the probe arms it). The c2 recipe
# class: the fresh venv + the wheel build (the in-place build/ is
# replaced; the installed battery venv is untouched).
set -uo pipefail
V=$HOME/mlx-rocm
VENV=$HOME/.venvs/mlx-rocm-p13
UV=$HOME/.local/bin/uv
E=$HOME/llama.cpp/evidence/p13-1218
echo "P132-BUILD-START $(date -u +%H:%M:%S) commit=$(git -C $V rev-parse --short HEAD)"
cd "$V" || exit 1
rm -rf build
"$UV" venv --python 3.14 --clear "$VENV"
"$UV" pip install --python "$VENV/bin/python" --quiet "setuptools>=80" "cmake>=3.25" typing_extensions huggingface_hub
"$UV" pip install --python "$VENV/bin/python" --quiet "mlx-lm==0.32.2"
CMAKE_ARGS="-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DMLX_BUILD_PYTHON_BINDINGS=ON -DCMAKE_BUILD_TYPE=Release"
[ -d /opt/rocm/lib/cmake ] && CMAKE_ARGS="$CMAKE_ARGS -DCMAKE_PREFIX_PATH=/opt/rocm"
CMAKE_ARGS="$CMAKE_ARGS" CMAKE_BUILD_PARALLEL_LEVEL=$(nproc) "$UV" pip install --python "$VENV/bin/python" --no-build-isolation "$V" > "$E/p132_build.log" 2>&1
echo "P132-BUILD-RC rc=$?"
"$VENV/bin/python" -c "import importlib.metadata as m; print('P132-WHEEL', m.version('mlx'))"
md5sum "$VENV/lib/python3.14/site-packages/mlx/lib/"*.so 2>/dev/null | head -3
echo "P132-BUILD-DONE $(date -u +%H:%M:%S)"
