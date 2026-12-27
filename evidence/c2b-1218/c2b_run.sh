#!/bin/bash
# C2b (cloudy C2 fix, 12-18): the A2 build (5692c70a) carries the G3 flag (3692be56
# is its ancestor), so C2 run-1 "bounded" arm was G3 scoping code, not the pre-G3
# bounded churn. The true deciding test: llama31-8b (the 16 GB-set face) x 3 arms,
# one session, one driver (the stamped repo driver by path, md5 24409117), the A2
# instrument ON in every arm:
#   arm bounded = the C2b build db23de31 (38d408df + the A2 log, NO G3 flag), the
#                 default 8 GiB growth regime (the pre-G3 bounded churn)
#   arm nocache = the A2 build 5692c70a, MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES=0
#                 (env override: no growth, the flag path never reached)
#   arm g3scope = the C2 build 57b45be4 (G3 3692be56 + the A2 log, the scoping)
# n=3 each, interleaved per round (bounded -> nocache -> g3scope).
set -u
BVENV=${BVENV-$HOME/.venvs/mlx-rocm-c2b/bin/python}
A2VENV=${A2VENV-$HOME/.venvs/mlx-rocm-a2/bin/python}
G3VENV=${G3VENV-$HOME/.venvs/mlx-rocm-c2/bin/python}
DRIVER=${DRIVER-/tmp/a2/work/harness/battery_driver.py}
OUT=${OUT-/tmp/c2b}
[ -n "$BVENV" ] || { echo "C2B-ABORT BVENV empty"; exit 1; }
[ -n "$A2VENV" ] || { echo "C2B-ABORT A2VENV empty"; exit 1; }
[ -n "$G3VENV" ] || { echo "C2B-ABORT G3VENV empty"; exit 1; }
[ -n "$DRIVER" ] || { echo "C2B-ABORT DRIVER empty"; exit 1; }
[ -n "$OUT" ] || { echo "C2B-ABORT OUT empty"; exit 1; }
mkdir -p "$OUT"
cd /tmp/a2/work
echo "C2B-START $(date -u +%H:%M:%S) driver_md5=$(md5sum "$DRIVER" | cut -d" " -f1)"
"$BVENV" -c "import importlib.metadata as m; print(\"C2B-BOUNDWHEEL\", m.version(\"mlx\"))"
"$A2VENV" -c "import importlib.metadata as m; print(\"C2B-A2WHEEL\", m.version(\"mlx\"))"
"$G3VENV" -c "import importlib.metadata as m; print(\"C2B-G3WHEEL\", m.version(\"mlx\"))"
for k in 1 2 3; do
  echo "C2B-ROUND-$k bounded $(date -u +%H:%M:%S)"
  "$BVENV" "$DRIVER" llama31-8b mlx-community/Llama-3.1-8B-Instruct-4bit "$OUT" "c2b-bounded-$k" > "$OUT/c2b-bounded-$k.log" 2>&1
  echo "C2B-RC bounded-$k rc=$?"
  echo "C2B-ROUND-$k nocache $(date -u +%H:%M:%S)"
  MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES=0 "$A2VENV" "$DRIVER" llama31-8b mlx-community/Llama-3.1-8B-Instruct-4bit "$OUT" "c2b-nocache-$k" > "$OUT/c2b-nocache-$k.log" 2>&1
  echo "C2B-RC nocache-$k rc=$?"
  echo "C2B-ROUND-$k g3scope $(date -u +%H:%M:%S)"
  "$G3VENV" "$DRIVER" llama31-8b mlx-community/Llama-3.1-8B-Instruct-4bit "$OUT" "c2b-g3scope-$k" > "$OUT/c2b-g3scope-$k.log" 2>&1
  echo "C2B-RC g3scope-$k rc=$?"
done
echo "C2B-DONE $(date -u +%H:%M:%S)"
