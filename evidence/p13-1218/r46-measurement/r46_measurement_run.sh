#!/bin/bash
set -u
out=/var/tmp/r46-measurement-$$
mkdir -p "$out"
printf '%s\n' "$out" > /var/tmp/r46-measurement-latest
printf 'R46-MEASUREMENT-RUN-DIR %s\n' "$out"
exec 9><HOME>/gpu.lock.1
if ! flock -n 9; then
  echo 'R46-MEASUREMENT-LOCK-HELD' | tee -a "$out/session.log"
  exit 4
fi
unset MLX_ROCM_DEQUANT_F32_PIN
TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME="$out/.cache" \
  R41_EXPECTED_SO_MD5=b11939180c1bb2d06d285c6b4093c60c \
  R41_ARMS=978 R41_REPS=10 R41_WARMUPS=3 R41_ROUNDS=1 \
  R41_SAVE_LOGITS=1 R41_STOP_ON_OUTPUT_GATE=0 R41_MAX_TOKENS=8 \
  R41_SESSION_BOUND=180 \
  R41_OUTPUT_REFERENCE=/var/tmp/r46-pipe-reference.json \
  R41_OUTPUT_REFERENCE_LABEL=R45_PIPE_ARM978_REP0 \
  timeout 200 <HOME>/.venvs/mlx-rocm-r46-measurement/bin/python \
  /var/tmp/r46_measurement_probe.py <HOME>/models/Phi-4-mini-instruct-q8full "$out" \
  > "$out/run.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$out/rc"
printf 'R46-MEASUREMENT-DONE %s rc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$rc" | tee -a "$out/session.log"
exit "$rc"
