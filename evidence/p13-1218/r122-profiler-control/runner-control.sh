#!/bin/bash
set -u
A=<HOME>/r116-attempt8
REPO=<HOME>/r116-retile
PYROOT=$A/venv/lib/python3.14/site-packages
DEPS=$A/deps
PY=$A/venv/bin/python
PAIRED_PROBE=<HOME>/r87-attempt1/r70_probe.py
TIMER_PROBE=$A/r115_probe.py
PROFILER=<HOME>/r94-rocm/core-7.14/bin/rocprofv3
MODEL=<HOME>/models/Phi-4-mini-instruct-q8full
MD5=$(cat "$A/wheel.so.md5")
HEAD=$(cat "$A/candidate.head")
CAP_S=240
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
unset PYTHONPATH MLX_SDPA_NO_WMMA FA_PROFILE MLX_ROCM_RETILE_ATTENTION R115_TIMER_ARM
ulimit -c 0
mkdir -p "$A/raw" "$A/logs" "$A/results"
log() { printf '%s\n' "$*" | tee -a "$A/session.log"; }
fail() { log "R116-RUN-ABORT $*"; exit 1; }
for path in "$PY" "$PAIRED_PROBE" "$TIMER_PROBE" "$PROFILER" "$MODEL" "$PYROOT/mlx/lib/libmlx.so"; do
  [ -e "$path" ] || fail "missing $path"
done
[ "$(git -C "$REPO" rev-parse HEAD)" = "$HEAD" ] || fail 'candidate head mismatch'
[ -z "$(git -C "$REPO" status --porcelain)" ] || fail 'candidate worktree not clean'
[ "$(md5sum "$PYROOT/mlx/lib/libmlx.so" | cut -d' ' -f1)" = "$MD5" ] || fail 'candidate wheel mismatch'
START_EPOCH=$(date +%s)
FAILED=0
run_arm() {
  local run_name=$1 flag_value=$2 mode=$3 timer=${4:-0}
  local remaining out trace logfile flag_env probe rc requested occupancy
  remaining=$((CAP_S - ($(date +%s) - START_EPOCH)))
  if [ "$remaining" -le 0 ]; then FAILED=1; log "R116-CAP-STOP run=$run_name"; return 124; fi
  out="$A/raw/$run_name"
  trace="$A/trace-$run_name"
  logfile="$A/logs/$run_name.log"
  mkdir -p "$out" "$trace"
  if [ "$flag_value" = 1 ]; then flag_env='env MLX_ROCM_RETILE_ATTENTION=1'; else flag_env='env -u MLX_ROCM_RETILE_ATTENTION'; fi
  probe=$PAIRED_PROBE
  if [ "$timer" = 1 ]; then probe=$TIMER_PROBE; fi
  log "R116-ARM-START run=$run_name flag=MLX_ROCM_RETILE_ATTENTION flag_value=$flag_value mode=$mode timer=$timer timeout_s=$remaining reps=10 cold_excluded=1 wheel_md5=$MD5"
  if [ "$mode" = profiled ]; then
    (
      cd "$REPO" || exit 1
      $flag_env PYTHONPATH="$PYROOT:$DEPS" R89_PYROOT="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE="R116_${run_name}" R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=1 MLX_ROCM_QMM_PATH_TRACE=1 R115_TIMER_ARM="$timer" \
        timeout "$remaining" "$PROFILER" --kernel-trace -d "$trace" -f csv -- "$PY" "$probe" phi4-mini "$MODEL" "$out" unprofiled
    ) >"$logfile" 2>&1
  else
    (
      cd "$REPO" || exit 1
      $flag_env PYTHONPATH="$PYROOT:$DEPS" R89_PYROOT="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE="R116_${run_name}" R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=1 MLX_ROCM_QMM_PATH_TRACE=1 R115_TIMER_ARM="$timer" \
        timeout "$remaining" "$PY" "$probe" phi4-mini "$MODEL" "$out" unprofiled
    ) >"$logfile" 2>&1
  fi
  rc=$?
  printf '%s\n' "$rc" >"$A/results/$run_name.rc"
  if [ -f "$out/phi4-mini-unprofiled.json" ]; then cp "$out/phi4-mini-unprofiled.json" "$A/results/$run_name.json"; fi
  requested=$(grep -o 'dynamic_smem=[0-9][0-9]*' "$logfile" | head -n 1 | cut -d= -f2)
  occupancy=$(grep -o 'blocks_per_CU=[0-9][0-9]*' "$logfile" | head -n 1 | cut -d= -f2)
  log "R116-ARM-DONE run=$run_name flag_value=$flag_value mode=$mode rc=$rc requested_lds_bytes=${requested:-unavailable} blocks_per_CU=${occupancy:-unavailable} source=device_query_or_unavailable"
  if [ "$mode" = profiled ]; then
    row_count=$("$PY" - "$trace" <<'PY'
import glob, sys
count = 0
for path in glob.glob(sys.argv[1] + '/gpu-host/*_kernel_trace.csv'):
    with open(path) as handle:
        count += max(0, sum(1 for _ in handle) - 1)
print(count)
PY
)
    log "R121-PROFILER-ROW-COUNT run=$run_name rows=$row_count"
    if [ "$row_count" -eq 0 ]; then FAILED=1; log "R121-PROFILER-NULL run=$run_name reason=zero_rows"; return 1; fi
    python3 - "$trace" "$run_name" "$requested" "$occupancy" >>"$A/session.log" 2>&1 <<'PY'
import csv, glob, json, sys
trace, run, requested, occupancy = sys.argv[1:]
found = False
for path in glob.glob(trace + '/gpu-host/*_kernel_trace.csv'):
    with open(path, newline='') as handle:
        for row in csv.DictReader(handle):
            name = row.get('Kernel_Name', '')
            if 'kernel_sdpa_flash_wmma' in name or 'wmma' in name.lower():
                print('R116-PROFILER-METRICS ' + json.dumps({'run': run, 'actual_vgpr': row.get('VGPR_Count'), 'profiler_lds_bytes': row.get('LDS_Block_Size'), 'requested_lds_bytes': requested, 'blocks_per_CU': occupancy, 'kernel': name}, sort_keys=True))
                found = True
                break
    if found:
        break
if not found:
    print('R116-PROFILER-METRICS ' + json.dumps({'run': run, 'actual_vgpr': 'unavailable', 'profiler_lds_bytes': 'unavailable', 'requested_lds_bytes': requested, 'blocks_per_CU': occupancy}, sort_keys=True))
PY
  fi
  if [ "$rc" -ne 0 ]; then FAILED=1; return "$rc"; fi
  return 0
}
run_pair() {
  local session=$1
  run_arm "$session-control-unprofiled" 0 unprofiled || exit $?
  run_arm "$session-candidate-unprofiled" 1 unprofiled || exit $?
  if [ "${R121_UNPROFILED_ONLY:-0}" != 1 ]; then
    run_arm "$session-control-profiled" 0 profiled || exit $?
    run_arm "$session-candidate-profiled" 1 profiled || exit $?
  fi
}
PROFILER_MD5=$(md5sum "$PROFILER" | cut -d' ' -f1)
PROFILER_BANNER=$("$PROFILER" --version 2>&1 | head -n 1)
log "R121-PROFILER-PREFLIGHT path=$PROFILER md5=$PROFILER_MD5 support_banner=$PROFILER_BANNER"
log "R116-RUN-START cap_s=$CAP_S sessions=s1,s2 timer=flag-off unprofiled_only=${R121_UNPROFILED_ONLY:-0}"
run_pair s1
run_pair s2
run_arm s1-flag-off-timer 0 unprofiled 1 || exit $?
exit "$FAILED"
