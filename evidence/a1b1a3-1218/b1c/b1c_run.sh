#!/bin/bash
# B1 zone-c resolution (cloudy corrected R5 rule (c), 12-18): the llama32-3b
# (paired -0.41%) and phi4-mini (paired -0.44%) faces sit between 0.4% and 1%.
# 3 paired runs on each face only, back-to-back (test then base, the B1 order),
# before ruling. No averaging, no explaining. The repo driver by path (H2).
set -u
TVENV=${TVENV-$HOME/.venvs/mlx-rocm-g3/bin/python}
TDRIVER=${TDRIVER-/tmp/g3/work/harness/battery_driver.py}
BVENV=${BVENV-$HOME/.venvs/mlx-rocm/bin/python}
BDRIVER=${BDRIVER-$HOME/mlx-rocm/harness/battery_driver.py}
OUT=${OUT-/tmp/b1c}
for v in TVENV TDRIVER BVENV BDRIVER OUT; do
  [ -n "${!v}" ] || { echo "B1C-ABORT $v empty" >&2; exit 1; }
done
TMD5=$(md5sum "$TDRIVER" 2>/dev/null | cut -d" " -f1 || true)
BMD5=$(md5sum "$BDRIVER" 2>/dev/null | cut -d" " -f1 || true)
[ -n "$TMD5" ] || { echo "B1C-ABORT TDRIVER missing" >&2; exit 1; }
[ -n "$BMD5" ] || { echo "B1C-ABORT BDRIVER missing" >&2; exit 1; }
[ "$TMD5" = "$BMD5" ] || { echo "B1C-ABORT driver mismatch: $TMD5 vs $BMD5" >&2; exit 1; }
mkdir -p "$OUT"
cd $HOME/mlx-rocm
echo "B1C-START $(date -u +%H:%M:%S) driver_md5=$TMD5"
echo "B1C-TEST-WHEEL $($TVENV -c "import importlib.metadata as m; print(m.version(\"mlx\"))")"
echo "B1C-BASE-WHEEL $($BVENV -c "import importlib.metadata as m; print(m.version(\"mlx\"))")"
for spec in "llama32-3b mlx-community/Llama-3.2-3B-Instruct-4bit" "phi4-mini models/Phi-4-mini-instruct-q8full"; do
  face=${spec%% *}; src=${spec#* }
  for k in 1 2 3; do
    echo "B1C-FACE-$face-$k test $(date -u +%H:%M:%S)"
    "$TVENV" "$TDRIVER" "$face" "$src" "$OUT" "b1c-$face-$k-test" > "$OUT/b1c-$face-$k-test.log" 2>&1
    echo "B1C-FACE-RC $face-$k-test rc=$?"
    echo "B1C-FACE-$face-$k base $(date -u +%H:%M:%S)"
    "$BVENV" "$BDRIVER" "$face" "$src" "$OUT" "b1c-$face-$k-base" > "$OUT/b1c-$face-$k-base.log" 2>&1
    echo "B1C-FACE-RC $face-$k-base rc=$?"
  done
done
echo "B1C-DONE $(date -u +%H:%M:%S)"
