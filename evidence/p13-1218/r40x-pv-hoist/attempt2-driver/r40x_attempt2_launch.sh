#!/bin/bash
set -u
SESSION=<HOME>/r40x-pv-hoist-attempt2-session
LIB=<HOME>/r40x-pv-hoist-target/mlx/lib/libmlx.so
EXPECTED=01fc70ed03dabca54b333821ebd0f839
mkdir -p "$SESSION/logs" "$SESSION/results"
exec >>"$SESSION/logs/launcher-stdout.log" 2>>"$SESSION/logs/launcher-stderr.log"
if [ -e "$SESSION/results/session.env" ]; then
  printf 'R40X-ATTEMPT2-PRIOR-SESSION\n'
  exit 2
fi
md5sum "$LIB" >"$SESSION/logs/launch-md5sum.log" 2>"$SESSION/logs/launch-md5sum.stderr"
cat "$SESSION/logs/launch-md5sum.log" >"$SESSION/logs/driver-stdout.log"
cat "$SESSION/logs/launch-md5sum.stderr" >"$SESSION/logs/driver-stderr.log"
actual=$(awk '{print $1}' "$SESSION/logs/launch-md5sum.log")
if [ "$actual" != "$EXPECTED" ]; then
  printf 'R40X-INSTALLED-MD5-MISMATCH expected=%s actual=%s\n' "$EXPECTED" "$actual"
  exit 3
fi
printf 'R40X-ATTEMPT2-LAUNCH installed_md5=%s proof=md5sum_file\n' "$actual"
cd <HOME>/r40x-pv-hoist || exit 4
<HOME>/.venvs/mlx-rocm-p13/bin/python <HOME>/r40x-pv-hoist-tools/r40x_driver_attempt2.py >>"$SESSION/logs/driver-stdout.log" 2>>"$SESSION/logs/driver-stderr.log"
rc=$?
printf 'R40X-LAUNCH-RC=%s\n' "$rc" >>"$SESSION/logs/driver-stderr.log"
exit "$rc"
