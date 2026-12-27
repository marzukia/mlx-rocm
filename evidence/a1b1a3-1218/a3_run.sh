#!/bin/bash
# A3 (cloudy code-read ruling 12-18 t4097, order A3): 20 fresh processes on the
# A2 build (the 2-line [gemm-decide] instrument, wheel 5692c70a), the flipping
# face (llama32-3b). A flipping run names the mechanism by construction
# ([gemm-decide] algo identity change across the flip + [gemm-ws]/[gemm-pipe]/
# [gemm-retry] transition lines at the flip point). The repo driver by path (H2).
set -u
VENV=${VENV-$HOME/.venvs/mlx-rocm-a2/bin/python}
DRIVER=${DRIVER-/tmp/a2/work/harness/battery_driver.py}
OUT=${OUT-/tmp/a3}
[ -n "$VENV" ] || { echo "A3-ABORT VENV empty"; exit 1; }
[ -n "$DRIVER" ] || { echo "A3-ABORT DRIVER empty"; exit 1; }
[ -n "$OUT" ] || { echo "A3-ABORT OUT empty"; exit 1; }
mkdir -p "$OUT"
cd /tmp/a2/work
echo "A3-START $(date -u +%H:%M:%S) driver_md5=$(md5sum "$DRIVER" | cut -d" " -f1)"
$VENV -c "import importlib.metadata as m; print(\"A3-WHEEL\", m.version(\"mlx\"))"
for k in $(seq 1 20); do
  echo "A3-RUN-a3-$k $(date -u +%H:%M:%S)"
  $VENV $DRIVER llama32-3b mlx-community/Llama-3.2-3B-Instruct-4bit $OUT a3-$k > $OUT/a3-$k.log 2>&1
  echo "A3-RUN-RC a3-$k rc=$?"
done
echo "A3-DONE $(date -u +%H:%M:%S)"
