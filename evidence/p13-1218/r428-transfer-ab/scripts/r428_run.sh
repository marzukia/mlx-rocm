#!/bin/bash
set -u
OUT=${OUT:-/var/tmp/r428-output}
REPO=${REPO:-/var/tmp/r424-lane3}
DEP=${DEP:-/var/tmp/r424-python3}
TOOLS=${TOOLS:-/var/tmp/r428-tools}
PY=${PY:-$HOME/.venvs/mlx-rocm-p13/bin/python}
PROBE=$TOOLS/r428_probe.py
SUMMARY=$TOOLS/r428_arm_summary.py
FINALIZE=$TOOLS/r428_finalize.py
LOCK=/var/tmp/gpu.lock.1
EXPECTED_HEAD=88bccd9fb5fd575242236bd992eeb91e15114faf
EXPECTED_WHEEL=bcef4da3ccaaac8b82aa09d71307c2d0
SESSION_BOUND=${SESSION_BOUND:-900}
PER_ARM_BOUND=${PER_ARM_BOUND:-120}
if [ "${DRY:-0}" != "1" ] && [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo "R428-ABORT output exists: $OUT"; exit 2; fi
if [ "$(git -C "$REPO" rev-parse HEAD)" != "$EXPECTED_HEAD" ]; then echo 'R428-ABORT source head'; exit 3; fi
if [ "$(md5sum "$REPO/python/mlx/lib/libmlx.so" | awk '{print $1}')" != "$EXPECTED_WHEEL" ]; then echo 'R428-ABORT wheel'; exit 4; fi
if [ "${DRY:-0}" = "1" ]; then
  if [ ! -f "$PROBE" ]; then echo "R428-DRY-ABORT missing=$PROBE"; exit 6; fi
  launcher=$(readlink -f "$PROBE")
  launcher_md5=$(md5sum "$launcher" | awk '{print $1}')
  wheel_md5=$(md5sum "$REPO/python/mlx/lib/libmlx.so" | awk '{print $1}')
  for face in phi4-mini llama31-8b qwen35-4b mistral-7b; do
    printf 'R428-DRY face=%s launcher=%s launcher_md5=%s wheel_md5=%s\n' "$face" "$launcher" "$launcher_md5" "$wheel_md5"
  done
  printf 'R428-DRY rc=0\n'
  exit 0
fi
mkdir -p "$OUT"
exec 9>>"$LOCK"
if ! flock -n 9; then echo 'R428-ABORT gpu lock held'; exit 5; fi
printf '%s\n' 'r428-transfer-ab' >&9
LOCKED=1
cleanup() { if [ "${LOCKED:-0}" = 1 ]; then flock -u 9; LOCKED=0; fi; }
trap cleanup EXIT
export HOME="${HOME:?HOME_REQUIRED}" TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MLX_ROCM_PREFILL_CACHE_RELEASE=0
export PYTHONPATH="$REPO/python:$DEP:$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages"
export R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$EXPECTED_WHEEL" R70_BINARY_SOURCE=R428_transfer_ab
export R70_ENGINE_CHANGE=R424_IDENTITY_SKIP R70_REPS=11 R70_GEN_TOKENS=0 R70_OUTPUT_GATE=1 R70_REQUIRE_RESIDENCY=1
: > "$OUT/SESSION.log"
printf 'R428_START iso=%s source_head=%s wheel=%s steady_reps=10 session_bound=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$EXPECTED_HEAD" "$EXPECTED_WHEEL" "$SESSION_BOUND" | tee -a "$OUT/SESSION.log"
run_rc=0
start=$(date +%s)
run_arm() {
  face=$1; pair=$2; arm=$3; model=$4
  now=$(date +%s)
  if [ $((now-start)) -ge $((SESSION_BOUND-20)) ]; then echo "R428-ABORT session bound face=$face pair=$pair arm=$arm" | tee -a "$OUT/SESSION.log"; run_rc=1; return 92; fi
  dir=$OUT/$face/pair$pair/$arm
  mkdir -p "$dir"
  if [ "$arm" = on ]; then export MLX_FA_IDENTITY_SKIP=1; else unset MLX_FA_IDENTITY_SKIP; fi
  unset MLX_FA_IDENTITY_COUNTER MLX_FA_RESCALE_ABLATE MLX_FA_V_DOUBLE_BUFFER
  expected=0; if [ "$arm" = on ]; then expected=1; fi
  timeout "$PER_ARM_BOUND" "$PY" "$PROBE" "$face" "$model" "$dir" unprofiled >"$dir/log" 2>&1
  rc=$?
  printf 'R428_RUN face=%s pair=%s arm=%s expected_flag=%s rc=%s dir=%s\n' "$face" "$pair" "$arm" "$expected" "$rc" "$dir" | tee -a "$OUT/SESSION.log"
  if [ "$rc" -ne 0 ]; then run_rc=1; return "$rc"; fi
  python3 "$SUMMARY" "$dir/log" "$dir/$face-unprofiled.json" "$dir/arm-summary.json" "$face" "$pair" "$arm" "$expected" | tee -a "$OUT/SESSION.log"
  summary_rc=${PIPESTATUS[0]}
  if [ "$summary_rc" -ne 0 ]; then run_rc=1; return "$summary_rc"; fi
  return 0
}
run_face() {
  face=$1; model=$2
  for pair in 1 2 3; do
    if [ $((pair % 2)) -eq 1 ]; then first=off; second=on; else first=on; second=off; fi
    if [ "$first" = off ]; then model_off=$model; model_on=$model; else model_off=$model; model_on=$model; fi
    run_arm "$face" "$pair" "$first" "$model"; rc1=$?
    run_arm "$face" "$pair" "$second" "$model"; rc2=$?
    if [ "$rc1" -ne 0 ] || [ "$rc2" -ne 0 ]; then run_rc=1; fi
  done
}
run_face phi4-mini $HOME/models/Phi-4-mini-instruct-q8full
run_face llama31-8b mlx-community/Llama-3.1-8B-Instruct-4bit
run_face qwen35-4b $HOME/models/Qwen3.5-4B-4bit
run_face mistral-7b mlx-community/Mistral-7B-Instruct-v0.3-4bit
python3 "$FINALIZE" "$OUT" | tee -a "$OUT/SESSION.log"
finalize_rc=${PIPESTATUS[0]}
if [ "$finalize_rc" -ne 0 ]; then run_rc=1; fi
printf 'R428_DONE iso=%s elapsed_s=%s rc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(( $(date +%s)-start ))" "$run_rc" | tee -a "$OUT/SESSION.log"
cleanup
trap - EXIT
exit "$run_rc"
