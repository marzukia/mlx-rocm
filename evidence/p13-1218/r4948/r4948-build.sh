#!/bin/bash
set -e
export CMAKE_ARGS="-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_PREFIX_PATH=/opt/rocm -Drocwmma_DIR=/opt/rocm/lib/cmake/rocwmma"
R=/var/tmp/r4948
echo BUILD-START $(date -u)
echo "CMAKE_ARGS=$CMAKE_ARGS"
/home/andryo/.local/bin/uv pip install --no-cache --python /home/andryo/.venvs/mlx-rocm-r4948-base/bin/python /var/tmp/r4948-base 2>&1 | tee $R/build-base.log
echo BUILD-BASE-DONE $(date -u)
/home/andryo/.local/bin/uv pip install --no-cache --python /home/andryo/.venvs/mlx-rocm-r4948-cand/bin/python /var/tmp/r4948-cand 2>&1 | tee $R/build-cand.log
echo BUILD-CAND-DONE $(date -u)
# battery tool shim per arm: harness copy plus one pinned EXPECTED_SO_MD5
# line per arm so the build trees stay at their named heads.
for d in base cand; do
  SO=/home/andryo/.venvs/mlx-rocm-r4948-$d/lib/python3.14/site-packages/mlx/lib/libmlx.so
  MD5=$(md5sum "$SO" | awk '{print $1}')
  echo "BUILD-SO-$d $MD5"
  rm -rf "$R/tool-$d"
  mkdir -p "$R/tool-$d/evidence/p13-1218"
  cp -r /var/tmp/r4948-base/harness "$R/tool-$d/harness"
  cp /var/tmp/r4948-base/evidence/p13-1218/decode_battery.py "$R/tool-$d/evidence/p13-1218/decode_battery.py"
  python3 - "$R/tool-$d/evidence/p13-1218/decode_battery.py" "$MD5" <<'EOF'
import re, sys
p, md5 = sys.argv[1], sys.argv[2]
s = open(p).read()
s = re.sub(r'EXPECTED_SO_MD5 = "[0-9a-f]{32}"', f'EXPECTED_SO_MD5 = "{md5}"', s)
open(p, "w").write(s)
EOF
  echo "BUILD-SHIM-$d pinned=$MD5"
done
