#!/bin/bash
set -u
OUT=/var/tmp/r420-cost
LOCK=/var/tmp/gpu.lock.1
PY=<HOME>/.venvs/mlx-rocm-p13/bin/python
PROBE=/var/tmp/r411_probe.py
MODEL=<HOME>/models/Phi-4-mini-instruct-q8full
if [ -e "$OUT" ]; then echo "R420-ABORT output exists"; exit 2; fi
mkdir -p "$OUT"
exec 9>>"$LOCK"
if ! flock -n 9; then echo "R420-ABORT lock held"; exit 4; fi
printf '%s\n' r420-cost-probe >&9
export HOME=<HOME> TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MLX_ROCM_PREFILL_CACHE_RELEASE=0
export PYTHONPATH=/var/tmp/r420-lane/python:/var/tmp/r420-python:<HOME>/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
export R70_REPO=/var/tmp/r420-lane R70_EXPECTED_SO_MD5=dc3b74cd5a4bbc397aeb2862e9ee13f5 R70_BINARY_SOURCE=R420_cost_probe R70_ENGINE_CHANGE=R420_RESCALE_ABLATION R70_GEN_TOKENS=0 R70_OUTPUT_GATE=1 R70_REPS=11
unset MLX_FA_IDENTITY_COUNTER
run_arm() {
  arm=$1
  dir=$2
  mkdir -p "$dir"
  if [ "$arm" = ablate ]; then export MLX_FA_RESCALE_ABLATE=1 COST_PROBE_OUTPUT_INTENTIONALLY_WRONG=1; else unset MLX_FA_RESCALE_ABLATE COST_PROBE_OUTPUT_INTENTIONALLY_WRONG; fi
  timeout 120s "$PY" "$PROBE" phi4-mini "$MODEL" "$dir" unprofiled >"$dir/log" 2>&1
  rc=$?
  printf 'R420_ARM=%s RC=%s\n' "$arm" "$rc" >> "$OUT/RESULTS.txt"
  return "$rc"
}
printf 'R420_COST_START_UTC=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT/STAMPS.txt"
run_arm off "$OUT/off"; OFF_RC=$?
run_arm ablate "$OUT/ablate"; ABLATE_RC=$?
flock -u 9
printf 'R420_COST_DONE_UTC=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/STAMPS.txt"
printf 'R420_OFF_RC=%s R420_ABLATE_RC=%s\n' "$OFF_RC" "$ABLATE_RC" >> "$OUT/STAMPS.txt"
if [ "$OFF_RC" -ne 0 ] || [ "$ABLATE_RC" -ne 0 ]; then exit 1; fi
exit 0
