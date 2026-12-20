#!/bin/bash
set -u
A="${R89_ATTEMPT_DIR:-$HOME/r89-attempt1}"
V="$HOME/r62-attempt1/venv/bin/python"
PYROOT="$HOME/r72-attempt2/candidate-python"
REPO="$HOME/r72-packed-read-v2"
PROBE="$A/r89_probe.py"
ANALYZER="$A/r89_analyze.py"
PROFILER="$HOME/models/radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3"
MODEL="$HOME/models/Phi-4-mini-instruct-q8full"
EXPECTED_MD5=6552c32444b5a7a4edced958511af1e9
EXPECTED_HEAD=8f68671939cc51b19cc868ba5c9e446c1154cfc8
EXPECTED_PROFILER_MD5=132cb6a860aa84f0457251da97f6aa73
CAP_S=60
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 MLX_ROCM_QMM_PATH_TRACE=1 R89_PYROOT="$PYROOT"
unset PYTHONPATH MLX_SDPA_NO_WMMA
ulimit -c 0
mkdir -p "$A/results" "$A/logs" "$A/raw"
log() { printf '%s\n' "$*" | tee -a "$A/session.log"; }
START_ISO=""
START_EPOCH=""
SESSION_SHELL_START=0
SHAPE_STOP=0
FAILED=0
write_env() {
  local done_iso done_epoch elapsed os_elapsed shell_elapsed machine_time conflict
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  done_epoch=$(date +%s)
  if test -n "$START_EPOCH"; then
    elapsed=$((done_epoch - START_EPOCH))
    os_elapsed=$elapsed
    shell_elapsed=$((SECONDS - SESSION_SHELL_START))
    machine_time=$os_elapsed
    if test "$shell_elapsed" -gt "$machine_time"; then machine_time=$shell_elapsed; fi
    conflict=0
    if test "$os_elapsed" -ne "$shell_elapsed"; then conflict=1; fi
  else
    elapsed=0; os_elapsed=0; shell_elapsed=0; machine_time=0; conflict=0
  fi
  {
    printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\n' "$START_ISO" "$START_EPOCH" "$done_iso" "$done_epoch"
    printf 'elapsed_s=%s\nos_elapsed_s=%s\nshell_elapsed_s=%s\nmachine_time_s=%s\nconflict=%s\n' "$elapsed" "$os_elapsed" "$shell_elapsed" "$machine_time" "$conflict"
    printf 'cap_s=%s\nshape_stop=%s\nfailed=%s\n' "$CAP_S" "$SHAPE_STOP" "$FAILED"
  } > "$A/session.env"
}
finish() {
  local rc done_iso done_epoch
  rc=$?
  trap - EXIT
  write_env
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  done_epoch=$(date +%s)
  log "R89-SESSION-DONE iso=$done_iso epoch=$done_epoch rc=$rc shape_stop=$SHAPE_STOP failed=$FAILED"
  if test -f "$ANALYZER"; then
    "$V" "$ANALYZER" full "$A" > "$A/analyze.log" 2>&1
    local analyze_rc=$?
    printf 'analyze_rc=%s\n' "$analyze_rc" >> "$A/session.env"
    "$V" "$ANALYZER" full "$A" >> "$A/analyze.log" 2>&1
    local final_rc=$?
    printf 'final_analyze_rc=%s\n' "$final_rc" >> "$A/session.env"
  fi
  exit "$rc"
}
trap finish EXIT
fail() { log "R89-ABORT $*"; exit 1; }
test -x "$V" || fail 'missing Python'
test -f "$PROBE" || fail 'missing probe'
test -f "$ANALYZER" || fail 'missing analyzer'
test -x "$PROFILER" || fail 'missing rocprofv3'
test -d "$REPO" || fail 'missing source repo'
test -d "$MODEL" || fail 'missing model'
actual_head=$(git -C "$REPO" rev-parse HEAD)
test "$actual_head" = "$EXPECTED_HEAD" || fail "source head mismatch $actual_head"
test -z "$(git -C "$REPO" status --porcelain)" || fail 'source worktree not clean'
actual_md5=$(md5sum "$PYROOT/mlx/lib/libmlx.so" | awk '{print $1}')
test "$actual_md5" = "$EXPECTED_MD5" || fail "wheel md5 mismatch $actual_md5"
profiler_md5=$(md5sum "$PROFILER" | awk '{print $1}')
test "$profiler_md5" = "$EXPECTED_PROFILER_MD5" || fail "profiler md5 mismatch $profiler_md5"
wheel_version=$(PYTHONPATH="$PYROOT" "$V" -c 'import importlib.metadata; print(importlib.metadata.version("mlx"))')
flag_grep_count=$(grep -R -a -F -o 'MLX_SDPA_NO_WMMA' "$PYROOT/mlx" 2>/dev/null | wc -l)
log "R89-PREFLIGHT venv=$V wheel_version=$wheel_version wheel_md5=$actual_md5 repo_head=$actual_head installed_package_grep_count=$flag_grep_count profiler=$PROFILER profiler_md5=$profiler_md5 tmpdir=$TMPDIR"
"$PROFILER" --version >> "$A/session.log" 2>&1
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then
  fail 'gpu.lock.1 held by another job'
fi
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
START_EPOCH=$(date +%s)
SESSION_SHELL_START=$SECONDS
log "R89-SESSION-START iso=$START_ISO epoch=$START_EPOCH cap_s=$CAP_S arms=default,alternative reps=10 cold_excluded=1 identity_basis=unprofiled profiled_basis=attribution_only"
run_arm() {
  local run_name=$1 arm=$2 mode=$3 remaining out trace start_iso start_epoch done_iso done_epoch rc flag_presence flag_value os_elapsed shell_elapsed machine_time conflict shell_start
  if test "$arm" = alternative; then export MLX_SDPA_NO_WMMA=1; else unset MLX_SDPA_NO_WMMA; fi
  remaining=$((CAP_S - ($(date +%s) - START_EPOCH)))
  if test "$remaining" -le 0; then
    log "R89-CAP-STOP run=$run_name remaining_s=$remaining"
    log "R89-ARM-DONE run=$run_name arm=$arm mode=$mode iso=$(date -u +%Y-%m-%dT%H:%M:%SZ) rc=124 abort=cap"
    FAILED=1
    return 124
  fi
  out="$A/raw/$run_name"
  trace="$A/trace-$arm"
  mkdir -p "$out" "$trace"
  start_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  start_epoch=$(date +%s)
  shell_start=$SECONDS
  flag_presence=0
  if test "${MLX_SDPA_NO_WMMA+x}" = x; then flag_presence=1; fi
  flag_value=${MLX_SDPA_NO_WMMA-<absent>}
  log "R89-ARM-START run=$run_name arm=$arm mode=$mode iso=$start_iso epoch=$start_epoch timeout_s=$remaining flag_presence=$flag_presence flag_value=$flag_value installed_package_grep_count=$flag_grep_count wheel_md5=$actual_md5 wheel_version=$wheel_version"
  if test "$mode" = profiled; then
    (
      cd "$REPO" || exit 1
      env PYTHONPATH="$PYROOT" R89_PYROOT="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$EXPECTED_MD5" R70_BINARY_SOURCE="R89_${run_name}" R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=1 timeout "$remaining" "$PROFILER" --kernel-trace -d "$trace" -f csv -- "$V" "$PROBE" phi4-mini "$MODEL" "$out" unprofiled
    ) > "$A/logs/$run_name.log" 2>&1
  else
    (
      cd "$REPO" || exit 1
      env PYTHONPATH="$PYROOT" R89_PYROOT="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$EXPECTED_MD5" R70_BINARY_SOURCE="R89_${run_name}" R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=1 timeout "$remaining" "$V" "$PROBE" phi4-mini "$MODEL" "$out" unprofiled
    ) > "$A/logs/$run_name.log" 2>&1
  fi
  rc=$?
  printf '%s\n' "$rc" > "$A/results/$run_name.rc"
  if test -f "$out/phi4-mini-unprofiled.json"; then cp "$out/phi4-mini-unprofiled.json" "$A/results/$run_name.json"; fi
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  done_epoch=$(date +%s)
  os_elapsed=$((done_epoch - start_epoch))
  shell_elapsed=$((SECONDS - shell_start))
  machine_time=$os_elapsed
  if test "$shell_elapsed" -gt "$machine_time"; then machine_time=$shell_elapsed; fi
  conflict=0
  if test "$os_elapsed" -ne "$shell_elapsed"; then conflict=1; fi
  log "R89-ARM-DONE run=$run_name arm=$arm mode=$mode iso=$done_iso epoch=$done_epoch rc=$rc os_elapsed_s=$os_elapsed shell_elapsed_s=$shell_elapsed machine_time_s=$machine_time conflict=$conflict"
  if test "$rc" -ne 0; then FAILED=1; fi
  return "$rc"
}
run_arm default-unprofiled default unprofiled
control_rc=$?
shape_ok=0
if test "$control_rc" -eq 0 && test -f "$A/results/default-unprofiled.json"; then
  shape_ok=$("$V" -c 'import json,statistics,sys; d=json.load(open(sys.argv[1])); w=[r["wall_ms"] for r in d.get("reps",[]) if not r.get("cold") and not r.get("error") and isinstance(r.get("wall_ms"),(int,float))]; m=statistics.median(w) if w else None; print(int(m is not None and 152.4 <= m <= 157.8))' "$A/results/default-unprofiled.json")
fi
log "R89-SHAPE-CHECK pass=$shape_ok band_ms=152.4-157.8"
if test "$shape_ok" = 1; then
  run_arm alternative-unprofiled alternative unprofiled
  run_arm default-profiled default profiled
  run_arm alternative-profiled alternative profiled
else
  SHAPE_STOP=1
  log 'R89-SHAPE-STOP session_yields_nothing=1'
fi
exit "$FAILED"
