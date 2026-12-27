#!/bin/bash
set -u
A="${R72_G5_DIR:-$HOME/r72-g5-attempt1}"
V="$HOME/r62-attempt1/venv/bin/python"
PROBE="$A/r70_probe.py"
ANALYZER="$A/r72_g5_analyze.py"
MISTRAL_MODEL="$HOME/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5"
LLAMA31_MODEL="$HOME/.cache/huggingface/hub/models--mlx-community--Llama-3.1-8B-Instruct-4bit/snapshots/90215b22ec18e72f623dde2ea7af4097025160e2"
PHI4_MODEL="$HOME/models/Phi-4-mini-instruct-q8full"
if [ ! -f "$PROBE" ] || [ ! -f "$ANALYZER" ]; then
  echo 'R72-G5-PREFLIGHT-ABORT missing probe or analyzer'
  exit 4
fi
mkdir -p "$A/board-python"
if [ ! -e "$A/board-python/mlx" ]; then ln -s "$HOME/r63-attempt4/board-mlx" "$A/board-python/mlx"; fi
if [ ! -e "$A/candidate-python" ]; then ln -s "$HOME/r72-attempt2/candidate-python" "$A/candidate-python"; fi
printf 'R72-G5-PREFLIGHT-WHEEL board_md5=%s candidate_md5=%s\n' "$(md5sum "$A/board-python/mlx/lib/libmlx.so" | awk '{print $1}')" "$(md5sum "$A/candidate-python/mlx/lib/libmlx.so" | awk '{print $1}')"
printf 'R72-G5-PREFLIGHT-ANALYZER path=%s md5=%s\n' "$ANALYZER" "$(md5sum "$ANALYZER" | awk '{print $1}')"
printf 'R72-G5-PREFLIGHT-PROBE path=%s md5=%s\n' "$PROBE" "$(md5sum "$PROBE" | awk '{print $1}')"
printf 'R72-G5-PREFLIGHT-PLAN measured_processes=12 faces=mistral-7b,llama31-8b,phi4-mini arms=board,candidate processes_per_arm=2 reps_per_process=10 identity_after_timed_reps shape_gate=phi4_board_152.4-157.8_ms_scatter_le_5.5\n'
resolve_arm() {
  face=$1
  arm=$2
  if [ "$arm" = board ]; then
    repo="$HOME/r73b-board-6312ad6"
    pythonpath="$A/board-python"
    expected_md5=7f741814096164ab1883328c11882965
    version=0.32.3.dev20261219+6312ad6c
    require=0
  else
    repo="$HOME/r72-packed-read-v2"
    pythonpath="$A/candidate-python"
    expected_md5=6552c32444b5a7a4edced958511af1e9
    version=0.32.3.dev20261220+8f686719
    require=1
  fi
  case "$face" in
    mistral-7b)
      model="$MISTRAL_MODEL"
      packed=4077395968
      scratch=117440512
      ;;
    llama31-8b)
      model="$LLAMA31_MODEL"
      packed=4517404672
      scratch=117440512
      ;;
    phi4-mini)
      model="$PHI4_MODEL"
      packed=4075960320
      scratch=0
      ;;
  esac
}
print_command() {
  face=$1
  arm=$2
  process=$3
  printf 'R72-G5-PREFLIGHT-COMMAND face=%s arm=%s process=%s packed_model_file_bytes=%s arm_scratch_bytes=%s requested_allocation_bytes=117440512 command="env PYTHONPATH=%s R70_REPO=%s R70_EXPECTED_SO_MD5=%s R70_BINARY_SOURCE=R72_G5_%s_%s R70_REQUIRE_RESIDENCY=%s R70_REPS=10 R70_OUTPUT_GATE=1 timeout 90s %s %s %s %s %s unprofiled"\n' "$face" "$arm" "$process" "$packed" "$scratch" "$pythonpath" "$repo" "$expected_md5" "$arm" "$version" "$require" "$V" "$PROBE" "$face" "$model" "$A/$face-$arm-process$process-raw"
}
for process in 1 2; do
  for face in mistral-7b llama31-8b phi4-mini; do
    for arm in board candidate; do
      resolve_arm "$face" "$arm"
      print_command "$face" "$arm" "$process"
    done
  done
done
dry_count=0
if [ "${R72_G5_PREFLIGHT_EXECUTE:-0}" = "1" ]; then
  exec 9>"$HOME/gpu.lock.1"
  if ! flock -n 9; then
    echo 'R72-G5-PREFLIGHT-ABORT gpu.lock.1 held by another job'
    exit 3
  fi
  for face in mistral-7b llama31-8b phi4-mini; do
    for arm in board candidate; do
      resolve_arm "$face" "$arm"
      out="$A/dry-$face-$arm-raw"
      mkdir -p "$out"
      (
        cd "$repo" || exit 1
        PYTHONPATH="$pythonpath" R70_REPO="$repo" R70_EXPECTED_SO_MD5="$expected_md5" R70_BINARY_SOURCE="R72_G5_${arm}_${version}" R70_REQUIRE_RESIDENCY="$require" R70_REPS=10 R70_OUTPUT_GATE=1 R72_G3_DRY_RUN=1 R72_G3_DRY_ALLOCATION_BYTES=117440512 timeout 90s "$V" "$PROBE" "$face" "$model" "$out" unprofiled
      ) >"$A/dry-$face-$arm-run.log" 2>&1
      rc=$?
      printf '%s\n' "$rc" >"$A/dry-$face-$arm-run.rc"
      printf 'R72-G5-PREFLIGHT-DRY-DONE face=%s arm=%s rc=%s\n' "$face" "$arm" "$rc"
      if [ "$rc" -ne 0 ]; then
        printf 'R72-G5-PREFLIGHT-DONE measured_processes=12 dry_processes=%s rc=%s\n' "$dry_count" "$rc"
        exit "$rc"
      fi
      dry_count=$((dry_count + 1))
    done
  done
fi
printf 'R72-G5-PREFLIGHT-DONE measured_processes=12 dry_processes=%s rc=0\n' "$dry_count"
exit 0
