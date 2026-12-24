#!/bin/bash
set -u
OUT=/var/tmp/r421-output
LOCK=/var/tmp/gpu.lock.1
PY=<HOME>/.venvs/mlx-rocm-p13/bin/python
PROBE=/var/tmp/r421_probe.py
MODEL=<HOME>/models/Phi-4-mini-instruct-q8full
if [ -e "$OUT" ]; then echo "R421-ABORT output directory exists: $OUT"; exit 2; fi
mkdir -p "$OUT"
exec 9>>"$LOCK"
if ! flock -n 9; then echo 'R421-ABORT gpu lock held'; exit 4; fi
printf '%s\n' 'r421-flag-print' >&9
LOCKED=1
cleanup() {
  if [ "${LOCKED:-0}" = 1 ]; then flock -u 9; LOCKED=0; fi
}
trap cleanup EXIT
export HOME=<HOME> TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MLX_ROCM_PREFILL_CACHE_RELEASE=0
export PYTHONPATH=/var/tmp/r421-lane/python:/var/tmp/r421-python:<HOME>/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
export R70_REPO=/var/tmp/r421-lane R70_EXPECTED_SO_MD5=3506ad2ea1166a84c2813ffe5f663fdf
export R70_BINARY_SOURCE=R421_flag_print R70_ENGINE_CHANGE=R421_FLAG_PRINT
export R70_GEN_TOKENS=0 R70_OUTPUT_GATE=1 R70_REPS=1
printf 'R421_START_UTC=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT/STAMPS.txt"
run_arm() {
  arm=$1
  dir=$2
  mkdir -p "$dir"
  if [ "$arm" = on ]; then export MLX_FA_V_DOUBLE_BUFFER=1; else unset MLX_FA_V_DOUBLE_BUFFER; fi
  timeout 120s "$PY" "$PROBE" phi4-mini "$MODEL" "$dir" unprofiled >"$dir/log" 2>&1
  rc=$?
  printf 'R421_ARM=%s RC=%s\n' "$arm" "$rc" >> "$OUT/RESULTS.txt"
  return "$rc"
}
run_arm off "$OUT/off"; OFF_RC=$?
run_arm on "$OUT/on"; ON_RC=$?
OFF_FLAGS=$(grep -c '^\[wmma-flag\] MLX_FA_V_DOUBLE_BUFFER=0$' "$OUT/off/log" 2>/dev/null || true)
ON_FLAGS=$(grep -c '^\[wmma-flag\] MLX_FA_V_DOUBLE_BUFFER=1$' "$OUT/on/log" 2>/dev/null || true)
printf 'R421_FLAG_COUNTS off=%s on=%s\n' "$OFF_FLAGS" "$ON_FLAGS" | tee -a "$OUT/RESULTS.txt"
printf 'R421_DONE_UTC=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/STAMPS.txt"
if [ "$OFF_RC" -ne 0 ] || [ "$ON_RC" -ne 0 ]; then exit 1; fi
if [ "$OFF_FLAGS" -lt 1 ] || [ "$ON_FLAGS" -lt 1 ]; then exit 92; fi
exit 0
