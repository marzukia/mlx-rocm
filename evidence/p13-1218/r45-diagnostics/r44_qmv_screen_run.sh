#!/bin/bash
set -u
out=/var/tmp/r44-qmv-screen-$$
mkdir -p "$out"
printf '%s\n' "$out" > /var/tmp/r44-qmv-screen-latest
printf 'R44-QMV-SCREEN-RUN-DIR %s label=C18_QMV_SCREEN_DIGEST_ONLY_NEVER_GRADED\n' "$out"
TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME="$out/.cache" R41_EXPECTED_SO_MD5=948ec28b6eb0874422b52f65b7909d60 R41_ARMS=420 R41_REPS=10 R41_WARMUPS=3 R41_ROUNDS=1 R41_SAVE_LOGITS=0 R41_STOP_ON_OUTPUT_GATE=0 R41_MAX_TOKENS=8 R41_SESSION_BOUND=60 timeout 180 <HOME>/.venvs/mlx-rocm-r41b/bin/python /var/tmp/r44_qmv_screen_probe.py <HOME>/models/Phi-4-mini-instruct-q8full "$out" > "$out/run.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$out/rc"
printf 'R44-QMV-SCREEN-DONE %s rc=%s label=C18_QMV_SCREEN_DIGEST_ONLY_NEVER_GRADED\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$rc"
exit "$rc"
