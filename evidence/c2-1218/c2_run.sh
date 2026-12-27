#!/bin/bash
# C2 (cloudy terminal four-fetch ruling 12-18, the deciding test): llama31-8b (the 16 GB-set face)
# x 3 arms, one session, one driver (the stamped repo driver by path, md5 24409117), the A2
# instrument ON in every arm: the bounded + nocache arms run the A2 build (5692c70a = base + log),
# the g3scope arm runs the C2 build (57b45be4 = G3 3692be56 + the A2 log). n=3 each, interleaved
# per round (bounded -> nocache -> g3scope), minimal session drift.
#   arm bounded = the A2 build, the default 8 GiB bounded cap (the churn regime)
#   arm nocache = the A2 build, MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES=0 (allowance OFF)
#   arm g3scope = the C2 build (the G3 working-set scoping: on the over-bound 16 GB set the flag
#                 fires, the active cap returns 0, the cache-off behavior)
set -u
A2VENV=${A2VENV-$HOME/.venvs/mlx-rocm-a2/bin/python}
C2VENV=${C2VENV-$HOME/.venvs/mlx-rocm-c2/bin/python}
DRIVER=${DRIVER-/tmp/a2/work/harness/battery_driver.py}
OUT=${OUT-/tmp/c2}
[ -n "$A2VENV" ] || { echo "C2-ABORT A2VENV empty"; exit 1; }
[ -n "$C2VENV" ] || { echo "C2-ABORT C2VENV empty"; exit 1; }
[ -n "$DRIVER" ] || { echo "C2-ABORT DRIVER empty"; exit 1; }
[ -n "$OUT" ] || { echo "C2-ABORT OUT empty"; exit 1; }
mkdir -p "$OUT"
cd /tmp/a2/work
echo "C2-START $(date -u +%H:%M:%S) driver_md5=$(md5sum "$DRIVER" | cut -d" " -f1)"
"$A2VENV" -c "import importlib.metadata as m; print(\"C2-A2WHEEL\", m.version(\"mlx\"))"
"$C2VENV" -c "import importlib.metadata as m; print(\"C2-C2WHEEL\", m.version(\"mlx\"))"
for k in 1 2 3; do
  echo "C2-ROUND-$k bounded $(date -u +%H:%M:%S)"
  "$A2VENV" "$DRIVER" llama31-8b mlx-community/Llama-3.1-8B-Instruct-4bit "$OUT" "c2-bounded-$k" > "$OUT/c2-bounded-$k.log" 2>&1
  echo "C2-RC bounded-$k rc=$?"
  echo "C2-ROUND-$k nocache $(date -u +%H:%M:%S)"
  MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES=0 "$A2VENV" "$DRIVER" llama31-8b mlx-community/Llama-3.1-8B-Instruct-4bit "$OUT" "c2-nocache-$k" > "$OUT/c2-nocache-$k.log" 2>&1
  echo "C2-RC nocache-$k rc=$?"
  echo "C2-ROUND-$k g3scope $(date -u +%H:%M:%S)"
  "$C2VENV" "$DRIVER" llama31-8b mlx-community/Llama-3.1-8B-Instruct-4bit "$OUT" "c2-g3scope-$k" > "$OUT/c2-g3scope-$k.log" 2>&1
  echo "C2-RC g3scope-$k rc=$?"
done
echo "C2-DONE $(date -u +%H:%M:%S)"
