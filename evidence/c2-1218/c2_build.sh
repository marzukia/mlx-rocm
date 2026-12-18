#!/bin/bash
set -euo pipefail
ROOT=$HOME/c2-work
VENV=$HOME/.venvs/mlx-rocm-c2
UV=$HOME/.local/bin/uv
echo "C2-BUILD-START $(date -u +%H:%M:%S) commit=$(git -C $ROOT rev-parse --short HEAD)"
cd $ROOT
rm -rf build
"$UV" venv --python 3.14 --clear "$VENV"
"$UV" pip install --python "$VENV/bin/python" --quiet "setuptools>=80" "cmake>=3.25" typing_extensions huggingface_hub
"$UV" pip install --python "$VENV/bin/python" --quiet "mlx-lm==0.32.2"
CMAKE_ARGS="-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DMLX_BUILD_PYTHON_BINDINGS=ON -DCMAKE_BUILD_TYPE=Release"
if [ -d /opt/rocm/lib/cmake ]; then CMAKE_ARGS="$CMAKE_ARGS -DCMAKE_PREFIX_PATH=/opt/rocm"; fi
printf "%s\n" "$CMAKE_ARGS" > "$ROOT/.build-flags.txt"
CMAKE_ARGS="$CMAKE_ARGS" CMAKE_BUILD_PARALLEL_LEVEL=$(nproc) "$UV" pip install --python "$VENV/bin/python" --no-build-isolation --quiet "$ROOT" 2>&1 | tail -5
echo "C2-BUILD-RC rc=$?"
"$VENV/bin/python" -c "import importlib.metadata as m; print(\"C2-WHEEL\", m.version(\"mlx\"))"
echo "C2-BUILD-DONE $(date -u +%H:%M:%S)"
