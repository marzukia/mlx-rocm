#!/bin/bash
set -u
REPO=/var/tmp/r219b-lane
OUT=<HOME>/tmp-r29/r219b-probe
mkdir -p "$OUT"
exec 9>><HOME>/gpu.lock.1
if ! flock -n 9; then
  echo 'R219B-ABORT gpu lock held'
  exit 4
fi
printf 'r219b-compile-only-probe-with-object-digest\n' >&9
export TMPDIR=<HOME>/tmp-r29
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
START_EPOCH=$(date +%s)
/usr/bin/hipcc -c "$REPO/mlx/backend/rocm/flash_attention_wmma.hip" -o "$OUT/flash_attention_wmma.o" -fPIC -DMLX_USE_ROCM --offload-arch=gfx1201 -I"$REPO" -I/usr/include -I/usr/include/c++/15 -I/usr/include/x86_64-linux-gnu/c++/15 -I/usr/include/c++/15/backward -I/usr/include/x86_64-linux-gnu -I/usr/include -I/usr/include/ -I/usr/include/hiprand -I/opt/rocm-7.2.0/include -std=c++20 > <HOME>/tmp-r29/r219b-probe.log 2>&1
RC=$?
OBJECT_MD5=missing
OBJECT_EXISTS=no
OBJECT_BYTES=0
if [ -f "$OUT/flash_attention_wmma.o" ]; then
  OBJECT_EXISTS=yes
  OBJECT_MD5=$(md5sum "$OUT/flash_attention_wmma.o" | cut -d' ' -f1)
  OBJECT_BYTES=$(stat -c %s "$OUT/flash_attention_wmma.o")
fi
DONE_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
DONE_EPOCH=$(date +%s)
ELAPSED=$((DONE_EPOCH - START_EPOCH))
printf 'start_iso=%s\ndone_iso=%s\nelapsed_s=%s\nrc=%s\nsource_head=%s\nform=COMPILE_ONLY_NO_INSTALL_NO_WHEEL\nobject_exists=%s\nobject_md5=%s\nobject_bytes=%s\n' "$START_ISO" "$DONE_ISO" "$ELAPSED" "$RC" "$(git -C "$REPO" rev-parse HEAD)" "$OBJECT_EXISTS" "$OBJECT_MD5" "$OBJECT_BYTES" > <HOME>/tmp-r29/r219b-probe-session.env
printf 'start_iso=%s done_iso=%s elapsed_s=%s rc=%s source_head=%s object_exists=%s object_md5=%s object_bytes=%s\n' "$START_ISO" "$DONE_ISO" "$ELAPSED" "$RC" "$(git -C "$REPO" rev-parse HEAD)" "$OBJECT_EXISTS" "$OBJECT_MD5" "$OBJECT_BYTES"
exit "$RC"
