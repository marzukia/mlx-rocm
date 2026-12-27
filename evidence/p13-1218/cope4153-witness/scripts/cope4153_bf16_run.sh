#!/bin/bash
set -u
root=/var/tmp/cope4153-bf16-explicit
mkdir -p "$root"
for route in exact pipe; do
  out="$root/$route"
  mkdir -p "$out/witness"
  cp "/var/tmp/cope4153-$route-logits.npy" "$out/logits_arm420.npy"
  TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME="$out/witness/.cache" \
    timeout 300 <HOME>/.venvs/mlx-rocm-r47-onewheel/bin/python \
    /var/tmp/cope4153_bf16_probe.py cpu <HOME>/r47-onewheel-worktree \
    <HOME>/models/Phi-4-mini-instruct-q8full /var/tmp/cope4153-hidden.npy \
    "$out/witness" > "$out/witness/run.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" > "$out/witness/rc"
  if test "$rc" -ne 0; then
    echo "COPE4153-$route-WITNESS-DEATH rc=$rc" | tee -a "$root/session.log"
    continue
  fi
  <HOME>/.venvs/mlx-rocm-r47-onewheel/bin/python /var/tmp/c18_compare.py "$out" 420 > "$out/compare.log" 2>&1
  crc=$?
  printf '%s\n' "$crc" > "$out/compare-rc"
  echo "COPE4153-$route-DONE witness_rc=$rc compare_rc=$crc" | tee -a "$root/session.log"
done
