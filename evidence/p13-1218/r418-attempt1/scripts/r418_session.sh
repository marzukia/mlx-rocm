#!/bin/bash
set -u
OUT=/var/tmp/r418-output
LOCK=/var/tmp/gpu.lock.1
PY=<HOME>/.venvs/mlx-rocm-p13/bin/python
PROBE=/var/tmp/r411_probe.py
MODEL=<HOME>/models/Phi-4-mini-instruct-q8full
CORE=/var/tmp/r418-lane/python/mlx/core.cpython-314-x86_64-linux-gnu.so
LIB=/var/tmp/r418-lane/python/mlx/lib/libmlx.so
if [ -e "$OUT" ]; then
  echo "R418-ABORT output directory exists: $OUT"
  exit 2
fi
mkdir -p "$OUT"
if [ -e "$LOCK" ]; then LOCK_BEFORE=$(cat "$LOCK"); else LOCK_BEFORE=ABSENT; fi
exec 9>>"$LOCK"
if ! flock -n 9; then
  echo "R418-ABORT gpu lock held"
  exit 4
fi
LOCKED=1
printf '%s\n' 'r418-v-double-buffer' >&9
cleanup() {
  if [ "${LOCKED:-0}" = 1 ]; then
    flock -u 9
    LOCKED=0
  fi
  printf 'R418_LOCK_STATE_AFTER=RELEASED\n' >> "$OUT/LOCK-STATE.txt" 2>/dev/null || true
}
trap cleanup EXIT
printf 'R418_LOCK_STATE_BEFORE=%s\n' "$LOCK_BEFORE" > "$OUT/LOCK-STATE.txt"
printf 'R418_LOCK_ACQUIRED=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/LOCK-STATE.txt"
export HOME=<HOME> TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MLX_ROCM_PREFILL_CACHE_RELEASE=0
export PYTHONPATH=/var/tmp/r418-lane/python:/var/tmp/r418-python:<HOME>/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
export R70_EXPECTED_SO_MD5=0e3e5a8cba5f34d618877d01c96b2456
export R70_BINARY_SOURCE=R418_flagged R70_REPO=/var/tmp/r418-lane
export R70_GEN_TOKENS=0 R70_OUTPUT_GATE=1 R70_ENGINE_CHANGE=R418_V_DOUBLE_BUFFER
run_probe() {
  arm=$1
  reps=$2
  dir=$3
  mkdir -p "$dir"
  if [ "$arm" = on ]; then export MLX_FA_V_DOUBLE_BUFFER=1; else unset MLX_FA_V_DOUBLE_BUFFER; fi
  R70_REPS=$reps timeout 120s "$PY" "$PROBE" phi4-mini "$MODEL" "$dir" unprofiled >"$dir/log" 2>&1
  rc=$?
  printf 'R418_RUN arm=%s reps=%s dir=%s rc=%s\n' "$arm" "$reps" "$dir" "$rc" >> "$OUT/RESULTS.txt"
  return "$rc"
}
: > "$OUT/FLAG-TRUTH.txt"
for arm in off on; do
  if [ "$arm" = on ]; then export MLX_FA_V_DOUBLE_BUFFER=1; else unset MLX_FA_V_DOUBLE_BUFFER; fi
  {
    printf 'ARM=%s\n' "$arm"
    "$PY" -c 'import sys, mlx.core as mx; print("VENV="+sys.executable); print("WHEEL_VERSION="+mx.__version__); print("CORE_SO="+mx.__file__); print("IMPORT_CHECK=PASS")' 2>&1
    printf 'LIB_SO=%s\nLIB_MD5=%s\nCORE_SO=%s\nCORE_MD5=%s\n' "$LIB" "$(md5sum "$LIB" | cut -d' ' -f1)" "$CORE" "$(md5sum "$CORE" | cut -d' ' -f1)"
    printf 'FLAG_GREP_COUNT_LIB=%s\nFLAG_GREP_COUNT_CORE=%s\n' "$(grep -ao MLX_FA_V_DOUBLE_BUFFER "$LIB" | wc -l)" "$(grep -ao MLX_FA_V_DOUBLE_BUFFER "$CORE" | wc -l)"
  } >> "$OUT/FLAG-TRUTH.txt"
done
printf 'R418_OUTPUT_GATE_START_UTC=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/STAMPS.txt"
run_probe off 1 "$OUT/gate-off"; GATE_OFF_RC=$?
run_probe on 1 "$OUT/gate-on"; GATE_ON_RC=$?
if [ "$GATE_OFF_RC" -ne 0 ] || [ "$GATE_ON_RC" -ne 0 ]; then
  echo "R418-ABORT output-gate arm rc off=$GATE_OFF_RC on=$GATE_ON_RC"
  exit 90
fi
python3 /var/tmp/r418_compare.py "$OUT/gate-off/phi4-mini-unprofiled.json" "$OUT/gate-on/phi4-mini-unprofiled.json" | tee -a "$OUT/OUTPUT-GATE.txt"
GATE_RC=${PIPESTATUS[0]}
if [ "$GATE_RC" -ne 0 ]; then exit 91; fi
printf 'R418_OUTPUT_GATE_DONE_UTC=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/STAMPS.txt"
printf 'R418_SESSION_START_UTC=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/STAMPS.txt"
SESSION_START=$(date +%s)
run_pair() {
  first=$1
  second=$2
  dir1=$3
  dir2=$4
  now=$(date +%s)
  if [ $((now-SESSION_START)) -ge 600 ]; then
    echo "R418-ABORT session bound reached"
    return 92
  fi
  run_probe "$first" 11 "$dir1"; RC1=$?
  if [ "$RC1" -ne 0 ]; then return "$RC1"; fi
  run_probe "$second" 11 "$dir2"; RC2=$?
  if [ "$RC2" -ne 0 ]; then return "$RC2"; fi
  python3 /var/tmp/r418_compare.py "$dir1/phi4-mini-unprofiled.json" "$dir2/phi4-mini-unprofiled.json" | tee -a "$OUT/OUTPUT-GATE.txt"
  return "${PIPESTATUS[0]}"
}
run_pair off on "$OUT/run1-off" "$OUT/run2-on"; PAIR1_RC=$?
if [ "$PAIR1_RC" -ne 0 ]; then exit "$PAIR1_RC"; fi
run_pair on off "$OUT/run3-on" "$OUT/run4-off"; PAIR2_RC=$?
if [ "$PAIR2_RC" -ne 0 ]; then exit "$PAIR2_RC"; fi
python3 /var/tmp/r418_compare.py "$OUT/run1-off/phi4-mini-unprofiled.json" "$OUT/run4-off/phi4-mini-unprofiled.json" | tee -a "$OUT/OUTPUT-GATE.txt"
CROSS_OFF_RC=${PIPESTATUS[0]}
python3 /var/tmp/r418_compare.py "$OUT/run2-on/phi4-mini-unprofiled.json" "$OUT/run3-on/phi4-mini-unprofiled.json" | tee -a "$OUT/OUTPUT-GATE.txt"
CROSS_ON_RC=${PIPESTATUS[0]}
if [ "$CROSS_OFF_RC" -ne 0 ] || [ "$CROSS_ON_RC" -ne 0 ]; then exit 93; fi
flock -u 9
LOCKED=0
printf 'R418_LOCK_STATE_AFTER=RELEASED\n' >> "$OUT/LOCK-STATE.txt"
printf 'R418_LOCK_FILE_OWNER=%s\n' "$(cat "$LOCK")" >> "$OUT/LOCK-STATE.txt"
printf 'R418_SESSION_DONE_UTC=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/STAMPS.txt"
printf 'R418_SESSION_ELAPSED_S=%s\n' "$(( $(date +%s)-SESSION_START ))" >> "$OUT/STAMPS.txt"
trap - EXIT
echo "R418-SESSION-DONE rc=0"
