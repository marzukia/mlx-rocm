#!/bin/bash
set -u
PROFILER=${1:?}
TRACE_DIR=${2:?}
shift 2
mkdir -p "$TRACE_DIR"
# rocprofv3 1.3.2 uses --kernel-trace -d TRACE -f csv, not the zero-row
# --kernel-trace true --output-format csv form used by the R169 attempt.
"$PROFILER" --kernel-trace -d "$TRACE_DIR" -f csv -- "$@"
rc=$?
rows=0
for trace in "$TRACE_DIR"/*_kernel_trace.csv; do
  [ -f "$trace" ] || continue
  lines=$(wc -l < "$trace")
  rows=$((rows + lines - 1))
done
printf 'R171-PROFILE-ROW-COUNT rows=%d rc=%d\n' "$rows" "$rc"
if [ "$rc" -ne 0 ]; then
  printf 'R171-PROFILE-ABORT reason=PROFILER_RC_%d\n' "$rc"
  exit "$rc"
fi
if [ "$rows" -eq 0 ]; then
  printf 'R171-PROFILE-ABORT reason=ZERO_TRACE_ROWS\n'
  exit 3
fi
printf 'R171-PROFILE-OK rows=%d\n' "$rows"
