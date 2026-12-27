#!/bin/bash
# R35: one unprofiled in-model card act, no build and no rocprofv3.
set -u
: "${R35_REPO:?}" "${R35_WHEEL:?}" "${R35_VENV:?}" "${R35_MODEL:?}" "${R35_OUT:?}" "${R35_GPU_LOCK:?}" "${R35_PROBE:?}" "${R35_ANALYZER:?}"
EXPECTED_MD5=${R35_EXPECTED_WHEEL_MD5:-50a0925663a0b98c6d6d47e49afdf8c6}
PY=$R35_VENV/bin/python
PYROOT=$R35_VENV/lib/python3.14/site-packages
WHEEL_SO=$R35_WHEEL/mlx/lib/libmlx.so
OUT=$R35_OUT
mkdir -p "$OUT/logs" "$OUT/results" "$OUT/raw"
if [ -e "$OUT/results/arm.env" ]; then printf 'R35-ABORT prior_session=%s\n' "$OUT/results/arm.env"; exit 2; fi
if [ ! -f "$WHEEL_SO" ]; then printf 'R35-ABORT missing=%s\n' "$WHEEL_SO"; exit 2; fi
MD5=$(md5sum "$WHEEL_SO" | cut -d' ' -f1)
if [ "$MD5" != "$EXPECTED_MD5" ]; then printf 'R35-ABORT wheel_mismatch=%s expected=%s\n' "$MD5" "$EXPECTED_MD5"; exit 2; fi
exec 9>>"$R35_GPU_LOCK"
if ! flock -n 9; then printf 'R35-ABORT gpu_lock_held\n'; exit 4; fi
printf 'r35-unprofiled-in-model\n' >&9
export TMPDIR=/var/tmp
CMD=(env -u R28_PHASE FA_PROFILE=1 TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0 PYTHONPATH="$R35_WHEEL:$PYROOT" R35_REPO="$R35_REPO" R35_EXPECTED_SO_MD5="$MD5" timeout 120 "$PY" "$R35_PROBE" "$R35_MODEL" "$OUT/raw")
{ printf 'R35-RESOLVED COMMAND'; printf ' %q' "${CMD[@]}"; printf '\n'; } | tee "$OUT/logs/driver.log"
printf 'R35-WHEEL-MD5 %s\n' "$MD5" | tee -a "$OUT/logs/driver.log"
start=$(date +%s)
printf 'R35-ARM-START epoch=%s iso=%s cap_s=120 wheel_md5=%s\n' "$start" "$(date -u -d "@$start" +%Y-%m-%dT%H:%M:%SZ)" "$MD5" | tee -a "$OUT/logs/driver.log"
(
  cd "$R35_REPO" || exit 1
  "${CMD[@]}"
) >"$OUT/logs/arm.log" 2>"$OUT/logs/arm.stderr.log"
arm_rc=$?
done=$(date +%s)
elapsed=$((done-start))
printf 'R35-ARM-DONE epoch=%s iso=%s elapsed_s=%s rc=%s\n' "$done" "$(date -u -d "@$done" +%Y-%m-%dT%H:%M:%SZ)" "$elapsed" "$arm_rc" | tee -a "$OUT/logs/driver.log"
printf 'start_epoch=%s\ndone_epoch=%s\nelapsed_s=%s\nrc=%s\nwheel_md5=%s\n' "$start" "$done" "$elapsed" "$arm_rc" "$MD5" > "$OUT/results/arm.env"
python3 "$R35_ANALYZER" "$OUT" | tee "$OUT/logs/analysis.log"
analysis_rc=${PIPESTATUS[0]}
printf 'R35-ANALYZE-DONE rc=%s\n' "$analysis_rc" | tee -a "$OUT/logs/driver.log"
if [ "$analysis_rc" -ne 0 ]; then exit "$analysis_rc"; fi
exit "$arm_rc"
