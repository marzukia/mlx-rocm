#!/bin/bash
set -e
export CMAKE_ARGS="-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_PREFIX_PATH=/opt/rocm -Drocwmma_DIR=/opt/rocm/lib/cmake/rocwmma"
echo BUILD-START $(date -u)
echo "CMAKE_ARGS=$CMAKE_ARGS"
/home/andryo/.local/bin/uv pip install --no-cache --python /home/andryo/.venvs/mlx-rocm-r4937-base/bin/python /var/tmp/r4937-base 2>&1 | tee /var/tmp/r4937-build-base.log
echo BUILD-BASE-DONE $(date -u)
/home/andryo/.local/bin/uv pip install --no-cache --python /home/andryo/.venvs/mlx-rocm-r4937-cand/bin/python /var/tmp/r4937-cand 2>&1 | tee /var/tmp/r4937-build-cand.log
echo BUILD-CAND-DONE $(date -u)
