#!/bin/bash
set -u
out=/var/tmp/r44-c18-$$
mkdir -p "$out"
printf '%s\n' "$out" > /var/tmp/r44-c18-latest
printf 'R44-C18-RUN-DIR %s\n' "$out"
fail=0
for spec in 'wmma:<HOME>/.venvs/mlx-rocm-r41b/bin/python:<AGENT_HOME>/work/r44_wmma_probe.py:948ec28b6eb0874422b52f65b7909d60' 'pipe:<HOME>/.venvs/mlx-rocm-r41b/bin/python:<AGENT_HOME>/work/r44_pipe_probe.py:948ec28b6eb0874422b52f65b7909d60' 'pipe_cold:<HOME>/.venvs/mlx-rocm-r41b/bin/python:<AGENT_HOME>/work/r44_pipe_cold_probe.py:cd6b3c8c93fe1ab93c11c80d1807f948'; do
  IFS=: read -r name py script expected <<< "$spec"
  # The probe copies are staged on <BOX>; use their remote paths.
  script="/var/tmp/r44_${name}_probe.py"
  if test "$name" = pipe_cold; then py=<HOME>/.venvs/mlx-rocm-r41/bin/python; fi
  mkdir -p "$out/$name"
  echo "R44-$name-START $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$out/session.log"
  TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME="$out/$name/.cache" R41_EXPECTED_SO_MD5="$expected" R41_ARMS=420,978 R41_REPS=1 R41_WARMUPS=2 R41_ROUNDS=1 R41_SAVE_LOGITS=1 R41_STOP_ON_OUTPUT_GATE=0 R41_MAX_TOKENS=8 R41_SESSION_BOUND=120 timeout 180 "$py" "$script" <HOME>/models/Phi-4-mini-instruct-q8full "$out/$name" > "$out/$name/run.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" > "$out/$name/rc"
  echo "R44-$name-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$rc" | tee -a "$out/session.log"
  if test "$rc" -ne 0; then fail=1; fi
done
exit "$fail"
