#!/bin/bash
# A2 neutrality gate (cloudy code-read ruling 12-18 t4097, order A2): 2 fresh
# runs on the A2 build (the 2-line [gemm-decide] instrument, wheel 5692c70a)
# must reproduce the banked digest + gate1 match + the [gemm-decide] lines
# present. The repo driver by path (H2).
set -u
VENV=${VENV-$HOME/.venvs/mlx-rocm-a2/bin/python}
DRIVER=${DRIVER-/tmp/a2/work/harness/battery_driver.py}
OUT=${OUT-/tmp/a2n}
[ -n "$VENV" ] || { echo "A2N-ABORT VENV empty"; exit 1; }
[ -n "$DRIVER" ] || { echo "A2N-ABORT DRIVER empty"; exit 1; }
[ -n "$OUT" ] || { echo "A2N-ABORT OUT empty"; exit 1; }
mkdir -p "$OUT"
cd /tmp/a2/work
echo "A2N-START $(date -u +%H:%M:%S) driver_md5=$(md5sum "$DRIVER" | cut -d" " -f1)"
$VENV -c "import importlib.metadata as m; print(\"A2N-WHEEL\", m.version(\"mlx\"))"
for k in 1 2; do
  echo "A2N-RUN-a2n-$k $(date -u +%H:%M:%S)"
  $VENV $DRIVER llama32-3b mlx-community/Llama-3.2-3B-Instruct-4bit $OUT a2n-$k > $OUT/a2n-$k.log 2>&1
  echo "A2N-RUN-RC a2n-$k rc=$?"
done
echo "A2N-DONE $(date -u +%H:%M:%S)"
