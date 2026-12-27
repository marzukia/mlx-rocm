#!/bin/bash
set -u
root=/var/tmp/r53-witness-guard-$$
mkdir -p "$root"
printf '%s\n' "$root" > /var/tmp/r53-witness-guard-latest
printf 'R53-RUN-DIR %s\n' "$root"
exec 9><HOME>/gpu.lock.1
if ! flock -n 9; then
  echo 'R53-LOCK-HELD' | tee -a "$root/session.log"
  exit 4
fi
: > "$root/session.log"
echo "R53-START $(date -u +%Y-%m-%dT%H:%M:%SZ) device=cpu" | tee -a "$root/session.log"
TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME="$root/cache" \
  timeout 300 <HOME>/.venvs/mlx-rocm-r47-onewheel/bin/python \
  /var/tmp/r53_witness_guard.py cpu <HOME>/r47-onewheel-worktree \
  <HOME>/models/Phi-4-mini-instruct-q8full /var/tmp/cope4153-hidden.npy "$root" \
  > "$root/run.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$root/rc"
echo "R53-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$rc" | tee -a "$root/session.log"
exit "$rc"
