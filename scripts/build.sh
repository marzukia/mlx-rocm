#!/usr/bin/env bash
# One build path for this box: ROCm from the box toolchain, GPU arch = the
# box GPU (default gfx1201; override MLX_ROCM_ARCH). Outputs a venv with the
# mlx python package installed and a smoke import at the end.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

ARCH=${MLX_ROCM_ARCH:-gfx1201}
JOBS=${JOBS:-$(nproc)}
VENV=${VENV:-$HOME/.venvs/mlx-rocm}
PY=${PY:-python3}

"$PY" -m venv "$VENV"
"$VENV/bin/pip" install --quiet --upgrade pip
"$VENV/bin/pip" install --quiet "setuptools>=80" "cmake>=3.25" typing_extensions

CMAKE_ARGS="-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=$ARCH -DMLX_BUILD_PYTHON_BINDINGS=ON -DCMAKE_BUILD_TYPE=Release" \
CMAKE_BUILD_PARALLEL_LEVEL=$JOBS \
"$VENV/bin/pip" install --no-build-isolation --quiet "$ROOT"

"$VENV/bin/python" - <<"PYEOF"
import mlx.core as m
print("mlx", m.__version__, "| devices:", m.devices())
PYEOF
