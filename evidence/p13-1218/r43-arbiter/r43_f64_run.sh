#!/bin/bash
set -u
out=/var/tmp/r43-f64-$$
mkdir -p "$out"
printf 'R43-RUN-DIR %s\n' "$out" | tee /var/tmp/r43-f64-latest
for dev in gpu cpu; do
  mkdir -p "$out/$dev"
  echo "R43-$dev-START $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$out/session.log"
  TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME="$out/$dev/.cache" timeout 300 <HOME>/.venvs/mlx-rocm-r41b/bin/python /var/tmp/r43_f64_probe.py "$dev" <HOME>/r41b-worktree <HOME>/models/Phi-4-mini-instruct-q8full /var/tmp/r41-arbiter-final.nYFjjm/out/arm420/hidden_first_decode.npy "$out/$dev" > "$out/$dev/run.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" > "$out/$dev/rc"
  echo "R43-$dev-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$rc" | tee -a "$out/session.log"
done
