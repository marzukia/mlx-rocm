#!/bin/bash
# RULING-4644: one same-wheel GATE0b pair with explicit output gates.
set -u -o pipefail
A=/var/tmp/r453c-floor
OUT=$A/gate0b-contain-4646-1
PROBE=$A/r452_decode_probe_gate0b.py
V=$A/venv-contain-4646
TREE=/var/tmp/r453c-floor/contain-4646-tree
DEP=/var/tmp/r446-python
MD5=43dae2d937817f59a721665c4005dc29
if [ ! -f "$PROBE" ] || [ ! -f "$V/lib/python3.14/site-packages/mlx/lib/libmlx.so" ]; then
  echo 'G0B-RERUN-ABORT missing probe or venv'
  exit 6
fi
actual=$(md5sum "$V/lib/python3.14/site-packages/mlx/lib/libmlx.so" | cut -d' ' -f1)
if [ "$actual" != "$MD5" ]; then
  echo "G0B-RERUN-ABORT wheel mismatch actual=$actual expected=$MD5"
  exit 7
fi
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then
  echo 'G0B-RERUN-ABORT output exists'
  exit 2
fi
mkdir -p "$OUT"
exec 9>>/var/tmp/gpu.lock.1
if ! flock -n 9; then
  echo 'G0B-RERUN-ABORT gpu lock held'
  exit 4
fi
printf '%s\n' 'r453c-gate0b-rerun-1' >&9
ulimit -c 0
export TMPDIR=/var/tmp XDG_CACHE_HOME=/var/tmp/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
export MLX_ROCM_PREFILL_CACHE_RELEASE=0 MLX_GDN_FUSE_MODEL=1
export MLX_ROCM_F32_LOGITS=0 MLX_ROCM_PACKED_WORD_OUTPUT=0
export R70_REPS=6 R70_OUTPUT_GATE=1 R70_REQUIRE_RESIDENCY=0 R446_DECODE=1
export R70_GEN_TOKENS=512 R140_PROMPT_JSON="$A/prompts/phi4-mini.json"
export PYTHONPATH="$TREE/python:$DEP:$V/lib/python3.14/site-packages"
export R70_REPO="$TREE" R70_EXPECTED_SO_MD5="$MD5"
: >"$OUT/session.log"
printf 'G0B_RERUN_START iso=%s wheel_md5=%s probe_md5=%s face=phi4-mini reps=6 cold_excluded=1 gen_tokens=512 wrapper=OFF\n' \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$MD5" "$(md5sum "$PROBE" | cut -d' ' -f1)" | tee -a "$OUT/session.log"
run_arm() {
  arm=$1
  dir="$OUT/$arm"
  mkdir -p "$dir"
  unset MLX_QMV_NO_WIDE
  if [ "$arm" = optout ]; then export MLX_QMV_NO_WIDE=1; fi
  export R70_BINARY_SOURCE="GATE0B_RERUN_$arm"
  printf 'G0B_RERUN_ARM_START arm=%s no_wide=%s wheel_md5=%s\n' "$arm" "${MLX_QMV_NO_WIDE:-absent}" "$MD5" | tee -a "$OUT/session.log"
  timeout 300 "$V/bin/python" "$PROBE" phi4-mini <HOME>/models/Phi-4-mini-instruct-q8full "$dir" unprofiled >"$dir/probe.log" 2>&1
  rc=$?
  printf 'G0B_RERUN_ARM_DONE arm=%s rc=%s\n' "$arm" "$rc" | tee -a "$OUT/session.log"
}
run_arm untreated
run_arm optout
python3 - "$OUT" <<'PY' | tee -a "$OUT/session.log"
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
rows = []
for arm in ('untreated', 'optout'):
    p = out / arm / 'phi4-mini-unprofiled.json'
    if not p.exists():
        print(f'G0B_RERUN_INVALID arm={arm} missing_json=true')
        rows.append(False)
        continue
    d = json.loads(p.read_text())
    ok = d.get('valid') is True and d.get('stream_bank_match') is True
    rows.append(ok)
    print(f'G0B_RERUN_JSON arm={arm} rc_valid={d.get("valid")} stream_bank_match={d.get("stream_bank_match")} stream_bank_scope={d.get("stream_bank_scope")} ok={ok}')
if not all(rows):
    raise SystemExit(5)
print('G0B_RERUN_GATES_PASS both_valid=true both_stream_bank_match=true')
PY
rc=$?
printf 'G0B_RERUN_DONE iso=%s validator_rc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$rc" | tee -a "$OUT/session.log"
exit "$rc"
