#!/bin/bash
# R4948 setup: clean build trees at record head 65de3ddd (base: no edits;
# cand: single-file qmm.hip route-selection hunk). Fresh venvs per arm.
# No stale build tree is reused: the r4946 trees (332d86c, uncommitted
# edits) are not used.
set -e
R=/var/tmp/r4948
mkdir -p "$R"
HEAD=65de3dddb1e338422b962339cb93a275983dcd38
echo "SETUP-START $(date -u)"
for d in base cand; do
  rm -rf "$R-$d"
  if [ "$d" = base ]; then
    git clone -q https://github.com/marzukia/mlx-rocm.git "$R-base"
  else
    git clone -q "$R-base" "$R-cand"
  fi
  git -C "$R-$d" checkout -q "$HEAD"
  echo "SETUP-TREE $d head=$(git -C "$R-$d" rev-parse HEAD) dirty=$(git -C "$R-$d" status --porcelain | wc -l)"
done
# cand: apply the route-selection hunk (471177ee, qmm.hip only)
git -C "$R-cand" apply --stat "$R/cand.patch" > "$R/cand-apply-stat.txt"
git -C "$R-cand" apply "$R/cand.patch"
echo "SETUP-CAND-DIFF files=$(git -C "$R-cand" diff --name-only) insertions=$(git -C "$R-cand" diff --shortstat | awk '{print $2}') deletions=$(git -C "$R-cand" diff --shortstat | awk '{print $4}')"
# fresh venvs per arm (python 3.14, as the r4937 venvs)
for d in base cand; do
  V=/home/andryo/.venvs/mlx-rocm-r4948-$d
  rm -rf "$V"
  /home/andryo/.local/bin/uv venv --python 3.14 "$V"
  echo "SETUP-VENV $d $V"
done
echo "SETUP-DONE $(date -u)"
