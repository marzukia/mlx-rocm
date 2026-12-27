#!/bin/bash
# Corrected R34 session: build, in-model admission, zero-work, capped probe.
set -u
: "${R34_REPO:?}" "${R34_TARGET:?}" "${R34_OUT:?}" "${R34_VENV:?}" "${R34_UV:?}" "${R34_MODEL:?}" "${R34_PROFILER:?}" "${R34_GPU_LOCK:?}" "${R34_PROBE:?}" "${R34_TOOLS:?}"
BUILD_TIMEOUT=${R34_BUILD_TIMEOUT:-180}
ARM_CAP=${R34_ARM_CAP:-120}
PY=$R34_VENV/bin/python
PYROOT=$R34_VENV/lib/python3.14/site-packages
OUT=$R34_OUT
mkdir -p "$OUT/logs" "$OUT/results" "$OUT/raw/admission" "$OUT/raw/probe" "$OUT/traces/admission" "$OUT/traces/zero-work" "$OUT/traces/probe"
if [ -e "$OUT/results/session.env" ]; then printf 'R34-ABORT prior_session=%s\n' "$OUT/results/session.env"; exit 2; fi
if [ -d "$R34_TARGET" ] && [ -n "$(ls -A "$R34_TARGET" 2>/dev/null)" ]; then printf 'R34-ABORT target_not_empty=%s\n' "$R34_TARGET"; exit 2; fi
exec 9>>"$R34_GPU_LOCK"
if ! flock -n 9; then printf 'R34-ABORT gpu_lock_held\n'; exit 4; fi
printf 'r34-corrected-session\n' >&9
export TMPDIR=/var/tmp
build_start=$(date +%s)
printf 'R34-BUILD-START epoch=%s iso=%s\n' "$build_start" "$(date -u -d "@$build_start" +%Y-%m-%dT%H:%M:%SZ)" | tee "$OUT/logs/build-driver.log"
(cd "$R34_REPO" && TMPDIR=/var/tmp timeout "$BUILD_TIMEOUT" "$R34_UV" pip install --python "$PY" --no-deps --reinstall --target "$R34_TARGET" "$R34_REPO") >"$OUT/build.log" 2>&1
build_rc=$?
build_done=$(date +%s)
build_elapsed=$((build_done-build_start))
printf 'R34-BUILD-DONE epoch=%s iso=%s elapsed_s=%s rc=%s\n' "$build_done" "$(date -u -d "@$build_done" +%Y-%m-%dT%H:%M:%SZ)" "$build_elapsed" "$build_rc" | tee -a "$OUT/logs/build-driver.log"
if [ "$build_rc" -ne 0 ]; then tail -40 "$OUT/build.log"; exit "$build_rc"; fi
WHEEL_SO=$R34_TARGET/mlx/lib/libmlx.so
if [ ! -f "$WHEEL_SO" ]; then printf 'R34-BUILD-FAIL missing=%s\n' "$WHEEL_SO"; exit 2; fi
MD5=$(md5sum "$WHEEL_SO" | cut -d' ' -f1)
printf 'R34-WHEEL-MD5 %s\n' "$MD5" | tee -a "$OUT/logs/build-driver.log"
printf 'build_elapsed_s=%s\nbuild_rc=%s\nwheel_md5=%s\n' "$build_elapsed" "$build_rc" "$MD5" > "$OUT/results/build.env"
admission_start=$(date +%s)
printf 'R34-ADMISSION-START epoch=%s iso=%s wheel_md5=%s\n' "$admission_start" "$(date -u -d "@$admission_start" +%Y-%m-%dT%H:%M:%SZ)" "$MD5" | tee "$OUT/logs/admission-driver.log"
(
  cd "$R34_REPO" || exit 1
  env -u FA_PROFILE -u R28_PHASE -u MLX_ROCM_DEQUANT_F32_PIN \
    TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0 \
    PYTHONPATH="$R34_TARGET:$PYROOT" R28_REPO="$R34_REPO" R28_EXPECTED_SO_MD5="$MD5" R28_REPS=3 \
    MLX_ROCM_RETILE_ATTENTION=0 MLX_ROCM_R159=1 MLX_ROCM_ATTENTION_KEY_TILE_128=0 MLX_ROCM_ATTENTION_M128=0 MLX_ROCM_ATTENTION_SPLIT_KEY=0 \
    timeout 90 "$R34_PROFILER" --pmc OccupancyPercent MeanOccupancyPerCU --kernel-trace -d "$OUT/traces/admission" -f csv -- \
    "$PY" "$R34_REPO/evidence/p13-1218/r28_phase_probe.py" "$R34_MODEL" control "$OUT/raw/admission"
) >"$OUT/logs/admission.log" 2>&1
admission_rc=$?
admission_done=$(date +%s)
admission_elapsed=$((admission_done-admission_start))
printf 'R34-ADMISSION-DONE epoch=%s iso=%s elapsed_s=%s rc=%s\n' "$admission_done" "$(date -u -d "@$admission_done" +%Y-%m-%dT%H:%M:%SZ)" "$admission_elapsed" "$admission_rc" | tee -a "$OUT/logs/admission-driver.log"
printf 'start_epoch=%s\ndone_epoch=%s\nelapsed_s=%s\nrc=%s\nwheel_md5=%s\n' "$admission_start" "$admission_done" "$admission_elapsed" "$admission_rc" "$MD5" > "$OUT/results/admission.env"
python3 "$R34_TOOLS" admission "$OUT"
gate_rc=$?
if [ "$gate_rc" -ne 0 ]; then printf 'R34-ADMISSION-STOP gate_rc=%s\n' "$gate_rc"; exit "$gate_rc"; fi
zero_start=$(date +%s)
(
  cd "$R34_REPO" || exit 1
  env -u R28_PHASE FA_PROFILE=1 TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0 \
    PYTHONPATH="$R34_TARGET:$PYROOT" R33_REPO="$R34_REPO" R33_EXPECTED_SO_MD5="$MD5" \
    timeout -k 2 15 "$R34_PROFILER" --pmc OccupancyPercent MeanOccupancyPerCU --kernel-trace -d "$OUT/traces/zero-work" -f csv -- \
    "$PY" -c 'import mlx.core as mx; a=mx.array([[1.0]*16 for _ in range(16)], dtype=mx.float32); mx.eval(mx.matmul(a,a))'
) >"$OUT/logs/zero-work.log" 2>&1
zero_rc=$?
zero_count=$(find "$OUT/traces/zero-work" -type f -size +0c | wc -l)
zero_done=$(date +%s)
printf 'R34-ZERO-WORK-DONE elapsed_s=%s rc=%s artifact_count=%s\n' "$((zero_done-zero_start))" "$zero_rc" "$zero_count"
printf 'elapsed_s=%s\nrc=%s\nartifact_count=%s\n' "$((zero_done-zero_start))" "$zero_rc" "$zero_count" > "$OUT/results/zero-work.env"
if [ "$zero_rc" -ne 0 ] || [ "$zero_count" -eq 0 ]; then printf 'R34-ZERO-WORK-STOP\n'; exit 2; fi
arm_start=$(date +%s)
printf 'R34-ARM-START epoch=%s iso=%s cap_s=%s wheel_md5=%s\n' "$arm_start" "$(date -u -d "@$arm_start" +%Y-%m-%dT%H:%M:%SZ)" "$ARM_CAP" "$MD5" | tee "$OUT/logs/arm-driver.log"
(
  cd "$R34_REPO" || exit 1
  env -u R28_PHASE FA_PROFILE=1 TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0 \
    PYTHONPATH="$R34_TARGET:$PYROOT" R33_REPO="$R34_REPO" R33_EXPECTED_SO_MD5="$MD5" \
    timeout "$ARM_CAP" "$R34_PROFILER" --pmc OccupancyPercent MeanOccupancyPerCU --kernel-trace -d "$OUT/traces/probe" -f csv -- \
    "$PY" "$R34_PROBE" "$R34_MODEL" "$OUT/raw/probe"
) >"$OUT/logs/probe.log" 2>&1
arm_rc=$?
arm_done=$(date +%s)
arm_elapsed=$((arm_done-arm_start))
printf 'R34-ARM-DONE epoch=%s iso=%s elapsed_s=%s rc=%s\n' "$arm_done" "$(date -u -d "@$arm_done" +%Y-%m-%dT%H:%M:%SZ)" "$arm_elapsed" "$arm_rc" | tee -a "$OUT/logs/arm-driver.log"
printf 'start_epoch=%s\ndone_epoch=%s\nelapsed_s=%s\nrc=%s\nwheel_md5=%s\n' "$arm_start" "$arm_done" "$arm_elapsed" "$arm_rc" "$MD5" > "$OUT/results/arm.env"
if [ "$arm_rc" -ne 0 ]; then exit "$arm_rc"; fi
python3 "$R34_TOOLS" final "$OUT"
final_rc=$?
printf 'build_elapsed_s=%s\nadmission_elapsed_s=%s\narm_elapsed_s=%s\nordered_elapsed_s=%s\nwheel_md5=%s\nfinal_rc=%s\n' "$build_elapsed" "$admission_elapsed" "$arm_elapsed" "$((build_elapsed+admission_elapsed+arm_elapsed))" "$MD5" "$final_rc" > "$OUT/results/session.env"
printf 'R34-SESSION-DONE final_rc=%s ordered_elapsed_s=%s wheel_md5=%s\n' "$final_rc" "$((build_elapsed+admission_elapsed+arm_elapsed))" "$MD5"
exit "$final_rc"
