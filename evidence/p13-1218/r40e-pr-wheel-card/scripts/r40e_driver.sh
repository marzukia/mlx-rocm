#!/bin/bash
set -u
OUT=<HOME>/r40e-session-20261221
REPO=<HOME>/r72-packed-read-v2-pr
TARGET=<HOME>/r72-pr-target-20261221
VENV=<HOME>/.venvs/mlx-rocm-p13
PYROOT=$VENV/lib/python3.14/site-packages
PY=$VENV/bin/python
UV=<HOME>/.local/bin/uv
PROBE=<HOME>/r168-build/r168_probe.py
IDENTITY_PROBE=<HOME>/r40e-tools/r170_identity_probe.py
R40_PROBE=<HOME>/r40-sgemm-tools/r40_probe.py
BOARD_TARGET=<HOME>/r40-sgemm-v2-target-20261221
CAP_S=600
mkdir -p "$OUT/logs" "$OUT/results" "$OUT/raw"
if [ -e "$OUT/results/session.env" ]; then printf 'R40E-ABORT prior_session=%s\n' "$OUT/results/session.env"; exit 2; fi
if [ -d "$TARGET" ] && [ -n "$(ls -A "$TARGET" 2>/dev/null)" ]; then printf 'R40E-ABORT target_not_empty=%s\n' "$TARGET"; exit 2; fi
exec 9>><HOME>/gpu.lock.1
if ! flock -n 9; then printf 'R40E-ABORT gpu_lock_held\n'; exit 4; fi
printf 'r40e-pr-wheel\n' >&9
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
unset PYTHONPATH MLX_SDPA_NO_WMMA FA_PROFILE R28_PHASE R140_PROMPT_JSON R141_PROMPT_JSON MLX_ROCM_R159 MLX_ROCM_RETILE_ATTENTION
ulimit -c 0
START_EPOCH=$(date +%s)
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
FAILED=0
CAP_STOPPED=0
MD5=UNKNOWN
log() { printf '%s\n' "$*" | tee -a "$OUT/logs/driver.log"; }
finish() {
  rc=$?
  [ "$rc" -ne 0 ] && FAILED=$((FAILED+1))
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  done_epoch=$(date +%s)
  {
    printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\n' "$START_ISO" "$START_EPOCH" "$done_iso" "$done_epoch"
    printf 'elapsed_s=%s\nfailed=%s\nrc=%s\nwheel_md5=%s\nsource_head=%s\ncap_s=%s\ncap_stopped=%s\ndecode=FROZEN\n' "$((done_epoch-START_EPOCH))" "$FAILED" "$rc" "$MD5" "$(git -C "$REPO" rev-parse HEAD 2>/dev/null || printf UNKNOWN)" "$CAP_S" "$CAP_STOPPED"
  } >"$OUT/results/session.env"
  log "R40E-SESSION-DONE iso=$done_iso elapsed_s=$((done_epoch-START_EPOCH)) rc=$rc failed=$FAILED cap_stopped=$CAP_STOPPED"
}
trap finish EXIT
log "R40E-START iso=$START_ISO cap_s=$CAP_S repo=$REPO target=$TARGET"
BASE_HEAD=$(git -C "$REPO" rev-parse HEAD)
BASE_PARENT=$(git -C "$REPO" rev-parse HEAD^)
REGISTER_COUNT=$(grep -c register_score "$REPO/mlx/backend/rocm/flash_attention_wmma.hip" || true)
printf 'R40E-BASE-PRESENCE head=%s parent=%s register_score_count=%s\n' "$BASE_HEAD" "$BASE_PARENT" "$REGISTER_COUNT" | tee -a "$OUT/logs/driver.log"
if [ "$BASE_HEAD" != ff7bb2589018cc079e375d65d5d44e89dc19fffc ] || [ "$REGISTER_COUNT" -ne 0 ]; then printf 'R40E-BASE-PRESENCE FAIL\n' | tee -a "$OUT/logs/driver.log"; exit 2; fi
printf 'R40E-BASE-PRESENCE PASS\n' | tee -a "$OUT/logs/driver.log"
BUILD_DIR=$REPO/build/temp.linux-x86_64-cpython-314/mlx.core
configure_start=$(date +%s)
printf 'R40E-CONFIGURE-START epoch=%s iso=%s build_dir=%s\n' "$configure_start" "$(date -u -d "@$configure_start" +%Y-%m-%dT%H:%M:%SZ)" "$BUILD_DIR" | tee -a "$OUT/logs/driver.log"
(cd "$REPO" && TMPDIR=/var/tmp timeout 180 cmake -S "$REPO" -B "$BUILD_DIR" -DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DMLX_BUILD_PYTHON_BINDINGS=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm -DPython_EXECUTABLE="$PY") >"$OUT/logs/configure.log" 2>&1
configure_rc=$?
configure_done=$(date +%s)
printf 'R40E-CONFIGURE-DONE epoch=%s iso=%s elapsed_s=%s rc=%s\n' "$configure_done" "$(date -u -d "@$configure_done" +%Y-%m-%dT%H:%M:%SZ)" "$((configure_done-configure_start))" "$configure_rc" | tee -a "$OUT/logs/driver.log"
if [ "$configure_rc" -ne 0 ]; then tail -40 "$OUT/logs/configure.log"; exit "$configure_rc"; fi
build_start=$(date +%s)
printf 'R40E-BUILD-START epoch=%s iso=%s build_budget_s=240\n' "$build_start" "$(date -u -d "@$build_start" +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$OUT/logs/driver.log"
(cd "$REPO" && TMPDIR=/var/tmp timeout 240 "$UV" pip install --python "$PY" --no-deps --reinstall --no-cache --target "$TARGET" "$REPO") >"$OUT/logs/build.log" 2>&1
build_rc=$?
build_done=$(date +%s)
build_elapsed=$((build_done-build_start))
printf 'R40E-BUILD-DONE epoch=%s iso=%s elapsed_s=%s rc=%s\n' "$build_done" "$(date -u -d "@$build_done" +%Y-%m-%dT%H:%M:%SZ)" "$build_elapsed" "$build_rc" | tee -a "$OUT/logs/driver.log"
if [ "$build_rc" -ne 0 ]; then tail -40 "$OUT/logs/build.log"; exit "$build_rc"; fi
WHEEL_SO=$TARGET/mlx/lib/libmlx.so
if [ ! -f "$WHEEL_SO" ]; then printf 'R40E-BUILD-FAIL missing_wheel\n'; exit 2; fi
MD5=$(md5sum "$WHEEL_SO" | cut -d' ' -f1)
ROCM_COUNT=$(nm -D "$WHEEL_SO" | grep -c rocm || true)
printf 'R40E-WHEEL-MD5 candidate=%s\nR40E-ROCM-SYMBOL-CENSUS count=%s library=%s\n' "$MD5" "$ROCM_COUNT" "$WHEEL_SO" | tee -a "$OUT/logs/driver.log"
if [ "$ROCM_COUNT" -le 0 ]; then printf 'R40E-BUILD-VOID rocm_symbol_count=0\n'; exit 2; fi
printf 'R40E-BUILD-GATES PASS configure=present rocm=enabled symbol_count=%s\n' "$ROCM_COUNT" | tee -a "$OUT/logs/driver.log"
printf 'build_elapsed_s=%s\nbuild_rc=%s\ncandidate_wheel_md5=%s\nrocm_symbol_count=%s\n' "$build_elapsed" "$build_rc" "$MD5" "$ROCM_COUNT" >"$OUT/results/build.env"
run_battery_round() {
  round=$1
  root=$OUT/battery-$round
  mkdir -p "$root/results"
  for face in llama32-3b phi4-mini mistral-7b llama31-8b gemma-4-e4b qwen35-4b nemotron-e4b; do
    elapsed=$(( $(date +%s) - START_EPOCH ))
    if [ "$elapsed" -ge "$CAP_S" ]; then CAP_STOPPED=1; FAILED=$((FAILED+1)); log "R40E-CAP-STOP face=$face elapsed_s=$elapsed"; return 0; fi
    case $face in
      llama32-3b) model=$HOME/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e; prompt=<HOME>/r140-partition/llama32-prompt.json ;;
      phi4-mini) model=$HOME/models/Phi-4-mini-instruct-q8full; prompt= ;;
      mistral-7b) model=$HOME/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5; prompt= ;;
      llama31-8b) model=$HOME/.cache/huggingface/hub/models--mlx-community--Llama-3.1-8B-Instruct-4bit/snapshots/90215b22ec18e72f623dde2ea7af4097025160e2; prompt= ;;
      gemma-4-e4b) model=$HOME/models/gemma-4-e4b-it-4bit; prompt= ;;
      qwen35-4b) model=$HOME/.cache/huggingface/hub/models--mlx-community--Qwen3.5-4B-4bit/snapshots/0e7ffd5c629ef7719d4cbc04069232580bfa9d9c; prompt= ;;
      nemotron-e4b) model=$HOME/models/Nemotron-3.5-Bolt-E4B-4bit; prompt= ;;
    esac
    out=$root/$face-raw
    logfile=$root/$face.log
    mkdir -p "$out"
    log "R40E-BATTERY-START round=$round face=$face elapsed_s=$elapsed flag=MLX_ROCM_R159 value=1"
    (
      cd "$REPO" || exit 1
      env MLX_ROCM_R159=1 PYTHONPATH="$TARGET:$PYROOT:$PYROOT" R89_PYROOT="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE="R40E_${round}_$face" R140_PROMPT_JSON="$prompt" R141_PROMPT_JSON="$prompt" R70_REQUIRE_RESIDENCY=0 R70_REPS=10 R70_OUTPUT_GATE=1 MLX_ROCM_QMM_PATH_TRACE=1 \
        timeout 90 "$PY" "$PROBE" "$face" "$model" "$out" unprofiled
    ) >"$logfile" 2>&1
    rc=$?
    printf '%s\n' "$rc" >"$root/results/$face.rc"
    if [ -f "$out/$face-unprofiled.json" ]; then cp "$out/$face-unprofiled.json" "$root/results/$face.json"; fi
    [ "$rc" -eq 0 ] || FAILED=$((FAILED+1))
    log "R40E-BATTERY-DONE round=$round face=$face rc=$rc"
  done
}
run_battery_round 1
run_battery_round 2
run_phi4_arm() {
  key=$1
  target=$2
  expected=$3
  mkdir -p "$OUT/raw/$key"
  log "R40E-PHI4-START arm=$key wheel_md5=$expected"
  (
    cd "$REPO" || exit 1
    env -u FA_PROFILE -u R28_PHASE -u MLX_ROCM_RETILE_ATTENTION -u MLX_ROCM_R159 TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0 \
      PYTHONPATH="$target:$PYROOT" R40_REPO="$REPO" R40_EXPECTED_SO_MD5="$expected" R40_ARM="$key" R40_VENV="$VENV" \
      timeout 120 "$PY" "$R40_PROBE" "$HOME/models/Phi-4-mini-instruct-q8full" "$OUT/raw/$key"
  ) >"$OUT/logs/$key.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" >"$OUT/results/$key.rc"
  [ "$rc" -eq 0 ] || FAILED=$((FAILED+1))
  log "R40E-PHI4-DONE arm=$key rc=$rc"
}
run_phi4_arm r40e-a1-board "$BOARD_TARGET" 50a0925663a0b98c6d6d47e49afdf8c6
run_phi4_arm r40e-a2-candidate "$TARGET" "$MD5"
run_phi4_arm r40e-a3-candidate "$TARGET" "$MD5"
run_phi4_arm r40e-a4-board "$BOARD_TARGET" 50a0925663a0b98c6d6d47e49afdf8c6
run_clean_cache_pair() {
  root=$OUT/clean-cache
  mkdir -p "$root/results"
  for face in llama31-8b mistral-7b; do
    elapsed=$(( $(date +%s) - START_EPOCH ))
    if [ "$elapsed" -ge "$CAP_S" ]; then CAP_STOPPED=1; FAILED=$((FAILED+1)); log "R40E-CAP-STOP clean_cache_face=$face elapsed_s=$elapsed"; return 0; fi
    case $face in
      llama31-8b) model=$HOME/.cache/huggingface/hub/models--mlx-community--Llama-3.1-8B-Instruct-4bit/snapshots/90215b22ec18e72f623dde2ea7af4097025160e2; prompt= ;;
      mistral-7b) model=$HOME/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5; prompt= ;;
    esac
    out=$root/$face-raw
    logfile=$root/$face.log
    mkdir -p "$out"
    log "R40E-CLEAN-CACHE-START face=$face elapsed_s=$elapsed"
    (
      cd "$REPO" || exit 1
      env MLX_ROCM_R159=1 PYTHONPATH="$TARGET:$PYROOT:$PYROOT" R89_PYROOT="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE="R40E_CLEAN_CACHE_$face" R140_PROMPT_JSON="$prompt" R141_PROMPT_JSON="$prompt" R70_REQUIRE_RESIDENCY=0 R70_REPS=10 R70_OUTPUT_GATE=1 MLX_ROCM_QMM_PATH_TRACE=1 \
        timeout 90 "$PY" "$PROBE" "$face" "$model" "$out" unprofiled
    ) >"$logfile" 2>&1
    rc=$?
    printf '%s\n' "$rc" >"$root/results/$face.rc"
    if [ -f "$out/$face-unprofiled.json" ]; then cp "$out/$face-unprofiled.json" "$root/results/$face.json"; fi
    [ "$rc" -eq 0 ] || FAILED=$((FAILED+1))
    log "R40E-CLEAN-CACHE-DONE face=$face rc=$rc"
  done
}
run_identity() {
  root=$OUT/identity
  mkdir -p "$root/results"
  for face in llama32-3b phi4-mini mistral-7b llama31-8b gemma-4-e4b qwen35-4b nemotron-e4b; do
    elapsed=$(( $(date +%s) - START_EPOCH ))
    if [ "$elapsed" -ge "$CAP_S" ]; then CAP_STOPPED=1; FAILED=$((FAILED+1)); log "R40E-CAP-STOP identity_face=$face elapsed_s=$elapsed"; return 0; fi
    case $face in
      llama32-3b) model=$HOME/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e; prompt=<HOME>/r140-partition/llama32-prompt.json ;;
      phi4-mini) model=$HOME/models/Phi-4-mini-instruct-q8full; prompt= ;;
      mistral-7b) model=$HOME/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5; prompt= ;;
      llama31-8b) model=$HOME/.cache/huggingface/hub/models--mlx-community--Llama-3.1-8B-Instruct-4bit/snapshots/90215b22ec18e72f623dde2ea7af4097025160e2; prompt= ;;
      gemma-4-e4b) model=$HOME/models/gemma-4-e4b-it-4bit; prompt= ;;
      qwen35-4b) model=$HOME/.cache/huggingface/hub/models--mlx-community--Qwen3.5-4B-4bit/snapshots/0e7ffd5c629ef7719d4cbc04069232580bfa9d9c; prompt= ;;
      nemotron-e4b) model=$HOME/models/Nemotron-3.5-Bolt-E4B-4bit; prompt= ;;
    esac
    out=$root/$face-raw
    logfile=$root/$face.log
    mkdir -p "$out"
    log "R40E-IDENTITY-START face=$face elapsed_s=$elapsed"
    (
      cd "$REPO" || exit 1
      env MLX_ROCM_R159=1 PYTHONPATH="$TARGET:$PYROOT:$PYROOT" R89_PYROOT="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE="R40E_IDENTITY_$face" R140_PROMPT_JSON="$prompt" R141_PROMPT_JSON="$prompt" R70_REQUIRE_RESIDENCY=0 R70_REPS=1 R70_OUTPUT_GATE=1 MLX_ROCM_QMM_PATH_TRACE=1 \
        timeout 90 "$PY" "$IDENTITY_PROBE" "$face" "$model" "$out" unprofiled
    ) >"$logfile" 2>&1
    rc=$?
    printf '%s\n' "$rc" >"$root/results/$face.rc"
    if [ -f "$out/$face-unprofiled.json" ]; then cp "$out/$face-unprofiled.json" "$root/results/$face.json"; fi
    [ "$rc" -eq 0 ] || FAILED=$((FAILED+1))
    log "R40E-IDENTITY-DONE face=$face rc=$rc"
  done
}
run_clean_cache_pair
run_identity
exit "$FAILED"
