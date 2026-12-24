#!/usr/bin/env bash
# One build path for this box: ROCm from the box toolchain, GPU arch = the
# box GPU (default gfx1201; override MLX_ROCM_ARCH). Creates a uv-managed
# venv (system python here ships no ensurepip/venv), builds the mlx python
# package into it, and smoke-imports at the end.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

ARCH=${MLX_ROCM_ARCH:-gfx1201}
JOBS=${JOBS:-$(nproc)}
VENV=${VENV:-$HOME/.venvs/mlx-rocm}
UV=${UV:-$HOME/.local/bin/uv}

"$UV" venv --python 3.14 --clear "$VENV"
"$UV" pip install --python "$VENV/bin/python" --quiet "setuptools>=80" "cmake>=3.25" typing_extensions huggingface_hub
"$UV" pip install --python "$VENV/bin/python" --quiet "mlx-lm==0.32.2"

CMAKE_ARGS="-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=$ARCH -DMLX_BUILD_PYTHON_BINDINGS=ON -DCMAKE_BUILD_TYPE=Release"

# Box toolchain: ROCm lib cmake configs (rocwmma & co) live under /opt/rocm
# (alternatives symlink), outside CMake's default /usr search.
if [ -d /opt/rocm/lib/cmake ]; then
  CMAKE_ARGS="$CMAKE_ARGS -DCMAKE_PREFIX_PATH=/opt/rocm"
fi

# Record the build compiler flags for the manifest (the profile-mismatch
# prevention: the wheel's compiler config is a named field, not assumed).
printf '%s\n' "$CMAKE_ARGS" > "$ROOT/.build-flags.txt"

CMAKE_ARGS="$CMAKE_ARGS" \
CMAKE_BUILD_PARALLEL_LEVEL=$JOBS \
"$UV" pip install --python "$VENV/bin/python" --no-build-isolation --quiet "$ROOT"

# P7 (cloudy 12-18): the allocator's cached-block release at the
# prefill boundary (the overlay is idempotent - the marker guard;
# the libmlx is untouched: the fix is a python-level call to the
# existing binding, so the wheel provenance = the libmlx digest +
# the generate.py md5, stamped per run by the battery driver).
"$VENV/bin/python" "$ROOT/scripts/p7_overlay.py" "$VENV/bin/python"

"$VENV/bin/python" - <<"PYEOF"
import mlx.core as m
print("mlx", m.__version__, "| default device:", m.default_device)
x = m.zeros((64, 64))
m.eval(x)
print("kernel ok, sum:", int(x.sum()))
PYEOF
