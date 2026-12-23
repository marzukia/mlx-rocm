#!/bin/bash
set -u
REPO=/var/tmp/r216-lane
OUT=<HOME>/tmp-r29/r216-probe
mkdir -p "$OUT"
exec 9>><HOME>/gpu.lock.1
if ! flock -n 9; then
  echo 'R216-ABORT gpu lock held'
  exit 4
fi
printf 'r216-compile-only-probe\n' >&9
export TMPDIR=<HOME>/tmp-r29
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
START_EPOCH=$(date +%s)
/usr/bin/hipcc -c "$REPO/mlx/backend/rocm/flash_attention_wmma.hip" -o "$OUT/flash_attention_wmma.o" -fPIC -DMLX_USE_ROCM --offload-arch=gfx1201 -I"$REPO" -I/usr/include -I/usr/include/c++/15 -I/usr/include/x86_64-linux-gnu/c++/15 -I/usr/include/c++/15/backward -I/usr/include/x86_64-linux-gnu -I/usr/include -I/usr/include/ -I/usr/include/hiprand -I/opt/rocm-7.2.0/include -std=c++20 > <HOME>/tmp-r29/r216-probe.log 2>&1
RC=$?
DONE_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
DONE_EPOCH=$(date +%s)
ELAPSED=$((DONE_EPOCH - START_EPOCH))
printf 'start_iso=%s\ndone_iso=%s\nelapsed_s=%s\nrc=%s\nsource_head=%s\nform=COMPILE_ONLY_NO_INSTALL_NO_WHEEL\n' "$START_ISO" "$DONE_ISO" "$ELAPSED" "$RC" "$(git -C "$REPO" rev-parse HEAD)" > <HOME>/tmp-r29/r216-probe-session.env
printf 'start_iso=%s done_iso=%s elapsed_s=%s rc=%s source_head=%s\n' "$START_ISO" "$DONE_ISO" "$ELAPSED" "$RC" "$(git -C "$REPO" rev-parse HEAD)"
exit "$RC"
