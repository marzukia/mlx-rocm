#!/bin/bash
set -u
OUT=${R454_G11_OUT:-/var/tmp/r454-g11-output}
TOOLS=${R454_G11_TOOLS:-/var/tmp/r454-g11-tools}
PROBE=$TOOLS/r454_g11_probe.py
PROV=$TOOLS/PROVENANCE.json
CONTROL=$TOOLS/control-provenance.json
PY=$HOME/.venvs/mlx-rocm-p13/bin/python
REPO=/var/tmp/r446-main
DEP=/var/tmp/r446-python
SITE=$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo 'GATE11-ABORT output exists'; exit 2; fi
mkdir -p "$OUT"
exec 9>>/var/tmp/gpu.lock.1
if ! flock -n 9; then echo 'GATE11-ABORT gpu lock held'; exit 4; fi
printf '%s\n' 'r454-gate11-cause-probe' >&9
ulimit -c 0
export HOME TMPDIR=/var/tmp XDG_CACHE_HOME=/var/tmp/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
export MLX_ROCM_PREFILL_CACHE_RELEASE=0 MLX_GDN_FUSE_MODEL=1 MLX_ROCM_F32_LOGITS=1 MLX_ROCM_LAST_POS_DEBUG=1
export MLX_ROCM_GEMM_F32_SOLUTION_INDEX=0 MLX_ROCM_GEMM_F32_BATCHED_SOLUTION_INDEX=0
export MLX_ROCM_PACKED_WORD_OUTPUT=0 R454_G11_REPO="$REPO"
export PYTHONPATH="$REPO/python:$DEP:$SITE"
unset MLX_ROCM_LAST_POS_LOGITS MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES MLX_ROCM_QMM_DEQUANT_CACHE_SIZE MLX_QMV_NO_WIDE MLX_ROCM_QMM_PATH_TRACE MLX_ROCM_DEQUANT_F32_PIN
START_EPOCH=$(date +%s)
SESSION_BOUND=300
actual_head=$(git -C "$REPO" rev-parse HEAD)
actual_wheel=$(md5sum "$REPO/python/mlx/lib/libmlx.so" | cut -d' ' -f1)
actual_harness=$(md5sum "$REPO/harness/f32_logits.py" | cut -d' ' -f1)
actual_engine=$(md5sum "$REPO/mlx/backend/rocm/gemms/hipblaslt_gemm.cpp" | cut -d' ' -f1)
actual_qmm=$(md5sum "$REPO/mlx/backend/rocm/quantized/qmm.hip" | cut -d' ' -f1)
printf 'GATE11_PREFLIGHT repo=%s head=%s wheel=%s harness=%s engine=%s qmm=%s packed_word_output=0 recipe_index=0 provenance=%s control=%s lock_mode=%s\n' "$REPO" "$actual_head" "$actual_wheel" "$actual_harness" "$actual_engine" "$actual_qmm" "$PROV" "$CONTROL" "$(stat -c '%a' /var/tmp/gpu.lock.1)" | tee "$OUT/preflight.log"
"$PY" - "$PROV" "$CONTROL" "$actual_head" "$actual_wheel" "$actual_harness" "$actual_engine" "$actual_qmm" <<'PY' | tee -a "$OUT/preflight.log"
import json
import sys
prov = json.load(open(sys.argv[1]))
control = json.load(open(sys.argv[2]))
actual = dict(zip(("repo_head", "wheel_md5", "harness_md5", "engine_md5", "qmm_md5"), sys.argv[3:]))
expected = prov["engine"]
board = control["board"]
checks = {
    "repo_head": actual["repo_head"] == expected["repo_head"] == board["head"],
    "wheel_md5": actual["wheel_md5"] == expected["wheel_md5"] == board["wheel_md5"],
    "harness_md5": actual["harness_md5"] == expected["harness_md5"] == board["harness_md5"],
    "engine_md5": actual["engine_md5"] == expected["engine_md5"],
    "qmm_md5": actual["qmm_md5"] == expected["qmm_md5"],
}
print("GATE11_PREFLIGHT_CHECK " + json.dumps({"checks": checks, "actual": actual}, sort_keys=True))
if not all(checks.values()):
    print("ABORT_WHEEL_MISMATCH")
    raise SystemExit(5)
PY
preflight_rc=${PIPESTATUS[0]}
if [ "$preflight_rc" -ne 0 ]; then printf 'GATE11_ABORT preflight_rc=%s\n' "$preflight_rc" | tee -a "$OUT/preflight.log"; exit 5; fi
printf 'GATE11_START iso=%s processes=4 faces=4 repeats_per_path=2 session_bound=%s expected_result_files=4\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$SESSION_BOUND" | tee -a "$OUT/session.log"
run_rc=0
stop=0
while IFS='|' read -r face model; do
  now=$(date +%s)
  remaining=$((SESSION_BOUND-(now-START_EPOCH)))
  if [ "$remaining" -lt 1 ]; then printf 'GATE11_ABORT session_bound elapsed_s=%s\n' "$((now-START_EPOCH))" | tee -a "$OUT/session.log"; stop=1; break; fi
  printf 'GATE11_FACE_START face=%s remaining_bound_s=%s\n' "$face" "$remaining" | tee -a "$OUT/session.log"
  timeout "$remaining" "$PY" "$PROBE" "$face" "$model" "$OUT" "$PROV" "$CONTROL" >"$OUT/$face.log" 2>&1
  probe_rc=$?
  if [ ! -f "$OUT/$face.json" ]; then printf '{"face":"%s","status":"ERROR","verdict":"NEAR_TIE_REFUTED","verdict_reason":"missing_result","error":"probe returned %s without a result"}\n' "$face" "$probe_rc" >"$OUT/$face.json"; fi
  printf 'GATE11_FACE_DONE face=%s probe_rc=%s result_file=true\n' "$face" "$probe_rc" | tee -a "$OUT/session.log"
  if [ "$probe_rc" -ne 0 ]; then run_rc=1; fi
done <<SPECS
gemma-4-e4b|$HOME/models/gemma-4-e4b-it-4bit
nemotron-e4b|$HOME/models/Nemotron-3.5-Bolt-E4B-4bit
qwen35-4b|$HOME/models/Qwen3.5-4B-4bit
llama32-3b|$HOME/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e
SPECS
result_files=$(find "$OUT" -maxdepth 1 -type f -name '*.json' | wc -l)
printf 'GATE11_DONE iso=%s elapsed_s=%s rc=%s result_files=%s expected_result_files=4 stop=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(( $(date +%s)-START_EPOCH ))" "$run_rc" "$result_files" "$stop" | tee -a "$OUT/session.log"
exit "$run_rc"
