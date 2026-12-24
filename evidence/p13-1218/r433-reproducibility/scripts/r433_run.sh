#!/bin/bash
set -u
OUT=${OUT:-/var/tmp/r433-output}
TOOLS=${TOOLS:-/var/tmp/r433-tools}
REPO=${REPO:-/var/tmp/r431-lane}
LIB_REPO=${LIB_REPO:-/var/tmp/r309-lane}
DEP=${DEP:-/var/tmp/r309-python}
PY=${PY:-$HOME/.venvs/mlx-rocm-p13/bin/python}
PROBE=$TOOLS/r433_probe.py
FINALIZE=$TOOLS/r433_finalize.py
LOCK=/var/tmp/gpu.lock.1
EXPECTED_HEAD=3bb833cbf45aa097a0c6d6849f821dfe6e28f4d2
EXPECTED_WHEEL=30e465268d539206082cfb8a48d07702
EXPECTED_GENERATE=4ad7ae0aa223e98f799cccc0f0149a0f
EXPECTED_CACHE=b42ec192015b9ec61f8645eed49922f7
EXPECTED_HARNESS_SHA256=1918fb605644ef9f80a9bb480f0f13e362372037c1faaf8c5e9441507a7243b3
SESSION_BOUND=${SESSION_BOUND:-300}
PER_ARM_BOUND=${PER_ARM_BOUND:-90}
if [ "${DRY:-0}" != 1 ] && [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo "R433-ABORT output exists: $OUT"; exit 2; fi
if [ "$(git -C "$REPO" rev-parse HEAD 2>/dev/null)" != "$EXPECTED_HEAD" ]; then echo "R433-ABORT source head: $(git -C "$REPO" rev-parse HEAD 2>/dev/null)"; exit 3; fi
wheel_md5=$(md5sum "$LIB_REPO/python/mlx/lib/libmlx.so" 2>/dev/null | awk '{print $1}')
if [ "$wheel_md5" != "$EXPECTED_WHEEL" ]; then echo "R433-ABORT wheel md5=$wheel_md5 expected=$EXPECTED_WHEEL"; exit 4; fi
for path in "$PROBE" "$FINALIZE" "$REPO/harness/run.py" "$REPO/harness/battery/identity_prompt.txt" "$DEP/mlx_lm/generate.py" "$DEP/mlx_lm/models/cache.py" "$PY"; do
  if [ ! -f "$path" ]; then echo "R433-ABORT missing=$path"; exit 5; fi
done
if ! cmp -s "$REPO/harness/battery/identity_prompt.txt" "$LIB_REPO/harness/battery/identity_prompt.txt"; then echo 'R433-ABORT prompt mismatch'; exit 6; fi
harness_sha=$(sha256sum "$REPO/harness/run.py" | awk '{print $1}')
if [ "$harness_sha" != "$EXPECTED_HARNESS_SHA256" ]; then echo "R433-ABORT harness sha256=$harness_sha"; exit 7; fi
generate_md5=$(md5sum "$DEP/mlx_lm/generate.py" | awk '{print $1}')
cache_md5=$(md5sum "$DEP/mlx_lm/models/cache.py" | awk '{print $1}')
if [ "$generate_md5" != "$EXPECTED_GENERATE" ] || [ "$cache_md5" != "$EXPECTED_CACHE" ]; then echo "R433-ABORT dependency digest generate=$generate_md5 cache=$cache_md5"; exit 8; fi
emit_specs() {
  cat <<EOF
phi4-mini|$HOME/models/Phi-4-mini-instruct-q8full|1|B
llama31-8b|mlx-community/Llama-3.1-8B-Instruct-4bit|1|B
gemma-4-e4b|$HOME/models/gemma-4-e4b-it-4bit|1|B
nemotron-e4b|$HOME/models/Nemotron-3.5-Bolt-E4B-4bit|1|B
llama32-3b|mlx-community/Llama-3.2-3B-Instruct-4bit|1|B
mistral-7b|mlx-community/Mistral-7B-Instruct-v0.3-4bit|1|B
qwen35-4b|$HOME/models/Qwen3.5-4B-4bit|1|B
EOF
}
if [ "${DRY:-0}" = 1 ]; then
  dry_rc=0
  free_bytes=$(df -B1 /var/tmp | awk 'NR==2 {print $4}')
  printf 'R433_DRY output_dir=%s free_bytes=%s source_head=%s wheel_md5=%s generate_md5=%s cache_md5=%s harness_sha256=%s session_bound=%s\n' "$OUT" "$free_bytes" "$EXPECTED_HEAD" "$wheel_md5" "$generate_md5" "$cache_md5" "$harness_sha" "$SESSION_BOUND"
  while IFS='|' read -r face model gen label; do
    case "$model" in
      /*) model_dir=$model ;;
      models/*) model_dir=$HOME/$model ;;
      *) cache=$HOME/.cache/huggingface/hub/models--${model//\//--}; model_dir=$(find "$cache/snapshots" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | head -1) ;;
    esac
    bytes=$(find -L "$model_dir" -name '*.safetensors' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {print s+0}')
    out_dir=$OUT/$face/$label
    case "$face" in
      phi4-mini) expected_tokens=978 ;;
      llama31-8b) expected_tokens=1022 ;;
      gemma-4-e4b) expected_tokens=982 ;;
      nemotron-e4b) expected_tokens=982 ;;
      llama32-3b) expected_tokens=1022 ;;
      mistral-7b) expected_tokens=1079 ;;
      qwen35-4b) expected_tokens=1005 ;;
    esac
    printf 'R433_DRY face=%s arm=%s gen_tokens=%s expected_tokens=%s resolved_model=%s weight_file_bytes=%s command="%s %s %s %s %s unprofiled" probe_md5=%s\n' "$face" "$label" "$gen" "$expected_tokens" "$model_dir" "$bytes" "$PY" "$PROBE" "$face" "$model" "$out_dir" "$(md5sum "$PROBE" | awk '{print $1}')"
    if [ -z "$model_dir" ] || [ "$bytes" -eq 0 ]; then dry_rc=1; fi
  done < <(emit_specs)
  printf 'R433_DRY rc=%s\n' "$dry_rc"
  exit "$dry_rc"
fi
mkdir -p "$OUT"
exec 9>>"$LOCK"
if ! flock -n 9; then echo "R433-ABORT gpu lock held"; exit 9; fi
printf '%s\n' 'r433-reproducibility' >&9
LOCKED=1
cleanup() { if [ "${LOCKED:-0}" = 1 ]; then flock -u 9; LOCKED=0; fi; }
trap cleanup EXIT
export HOME="${HOME:?HOME_REQUIRED}" TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MLX_ROCM_PREFILL_CACHE_RELEASE=0 ROCR_VISIBLE_DEVICES=0
export PYTHONPATH="$LIB_REPO/python:$DEP:$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages"
export R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$EXPECTED_WHEEL" R70_BINARY_SOURCE=R433_graded_region
export R70_ENGINE_CHANGE=R433_GRADED_REGION R70_REPS=11 R70_OUTPUT_GATE=1 R70_REQUIRE_RESIDENCY=1
: > "$OUT/SESSION.log"
start=$(date +%s)
printf 'R433_START iso=%s source_head=%s wheel_md5=%s arms=7 processes=7 repetitions_per_arm=11 session_bound=%s reference=R431_attempt2_clean\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$EXPECTED_HEAD" "$wheel_md5" "$SESSION_BOUND" | tee -a "$OUT/SESSION.log"
printf 'R433_COUNT pairs=0 arms=7 processes=7 repetitions_per_arm=11 cold_excluded=1 steady_reps=10 unpaired_arms=7 total_repetitions=77 cross_session_reference_pairs=7 reference=R431_attempt2_clean\n' | tee -a "$OUT/SESSION.log"
run_arm() {
  face=$1; model=$2; gen=$3; label=$4
  now=$(date +%s); elapsed=$((now-start))
  if [ "$elapsed" -ge $((SESSION_BOUND-10)) ]; then printf 'R433-ABORT session bound face=%s arm=%s elapsed_s=%s\n' "$face" "$label" "$elapsed" | tee -a "$OUT/SESSION.log"; return 92; fi
  remaining=$((SESSION_BOUND-elapsed)); bound=$PER_ARM_BOUND
  if [ "$remaining" -lt "$bound" ]; then bound=$remaining; fi
  if [ "$bound" -lt 1 ]; then printf 'R433-ABORT no time remains face=%s arm=%s\n' "$face" "$label" | tee -a "$OUT/SESSION.log"; return 92; fi
  dir=$OUT/$face/$label; mkdir -p "$dir"
  current_wheel=$(md5sum "$LIB_REPO/python/mlx/lib/libmlx.so" | awk '{print $1}')
  probe_md5=$(md5sum "$PROBE" | awk '{print $1}')
  printf 'R433_ARM_START face=%s arm=%s gen_tokens=%s wheel_md5=%s probe_md5=%s bound_s=%s dir=%s\n' "$face" "$label" "$gen" "$current_wheel" "$probe_md5" "$bound" "$dir" | tee -a "$OUT/SESSION.log"
  export R70_GEN_TOKENS="$gen"
  timeout "$bound" "$PY" "$PROBE" "$face" "$model" "$dir" unprofiled >"$dir/log" 2>&1
  rc=$?
  printf 'R433_RUN face=%s arm=%s gen_tokens=%s rc=%s dir=%s\n' "$face" "$label" "$gen" "$rc" "$dir" | tee -a "$OUT/SESSION.log"
  if [ "$rc" -ne 0 ]; then return "$rc"; fi
  result=$dir/$face-unprofiled.json
  if [ ! -f "$result" ]; then printf 'R433-ABORT missing result=%s\n' "$result" | tee -a "$OUT/SESSION.log"; return 93; fi
  python3 - "$result" "$EXPECTED_HEAD" "$EXPECTED_WHEEL" "$gen" <<'PY'
import json
import sys
path, head, wheel, gen = sys.argv[1:]
data = json.load(open(path))
errors = []
if data.get("repo_head") != head: errors.append("repo_head")
if data.get("wheel_so_md5") != wheel: errors.append("wheel_so_md5")
if data.get("job_form") != f"identity_run_gen_tokens_{gen}": errors.append("job_form")
if not data.get("valid") or not data.get("complete"): errors.append("valid_or_complete")
if data.get("steady", {}).get("n") != 10: errors.append("steady_n")
if data.get("output_gate", {}).get("count") != 8: errors.append("output_gate")
if errors:
    print("R433_GATE_FAIL " + " ".join(errors), flush=True)
    sys.exit(1)
print("R433_GATE_OK face=%s job_form=%s wheel_md5=%s" % (data["face"], data["job_form"], data["wheel_so_md5"]), flush=True)
PY
  check_rc=$?
  if [ "$check_rc" -ne 0 ]; then printf 'R433-ABORT result gate face=%s arm=%s rc=%s\n' "$face" "$label" "$check_rc" | tee -a "$OUT/SESSION.log"; return "$check_rc"; fi
  return 0
}
run_rc=0
while IFS='|' read -r face model gen label; do
  if ! run_arm "$face" "$model" "$gen" "$label"; then run_rc=1; break; fi
done < <(emit_specs)
elapsed=$(( $(date +%s)-start ))
python3 "$FINALIZE" "$OUT" "$REPO" "$run_rc" "$elapsed" "${R433_REFERENCE:-/var/tmp/r431-output-attempt3}" | tee -a "$OUT/SESSION.log"
finalize_rc=${PIPESTATUS[0]}
if [ "$finalize_rc" -ne 0 ]; then run_rc=1; fi
printf 'R433_DONE iso=%s elapsed_s=%s rc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$elapsed" "$run_rc" | tee -a "$OUT/SESSION.log"
cleanup
trap - EXIT
exit "$run_rc"
