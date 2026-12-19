#!/bin/bash
set -u
out=/var/tmp/r45-witness-$$
mkdir -p "$out"
printf '%s\n' "$out" > /var/tmp/r45-witness-latest
printf 'R45-WITNESS-RUN-DIR %s\n' "$out"
exec 9><HOME>/gpu.lock.1
if ! flock -n 9; then
  echo 'R45-WITNESS-LOCK-HELD' | tee -a "$out/session.log"
  exit 4
fi
unset R41_OUTPUT_REFERENCE MLX_ROCM_DEQUANT_F32_PIN
TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME="$out/.cache" \
  R41_EXPECTED_SO_MD5=f295518bf378d017a73df1bf51e6d547 \
  R41_ARMS=978 R41_REPS=3 R41_WARMUPS=2 R41_ROUNDS=1 \
  R41_SAVE_LOGITS=1 R41_STOP_ON_OUTPUT_GATE=0 R41_MAX_TOKENS=8 \
  R41_SESSION_BOUND=120 \
  timeout 180 <HOME>/.venvs/mlx-rocm-r45-witness/bin/python \
  /var/tmp/r45_witness_probe.py <HOME>/models/Phi-4-mini-instruct-q8full "$out" \
  > "$out/run.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$out/rc"
printf 'R45-WITNESS-DONE %s rc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$rc" | tee -a "$out/session.log"
exit "$rc"
