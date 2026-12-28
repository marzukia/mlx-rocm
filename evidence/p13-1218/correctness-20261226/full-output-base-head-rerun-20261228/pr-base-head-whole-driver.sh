#!/bin/bash
set -u -o pipefail
BASE_T=<VAR_TMP>/pr-base-a684-git-20261228
BASE_V=<VAR_TMP>/pr-base-a684-venv
HEAD_T=<VAR_TMP>/pr39-full-git-20261228
HEAD_V=<VAR_TMP>/pr39-full-venv-2
PROBE=<VAR_TMP>/r452_whole_output_probe.py
KEY=<VAR_TMP>/whole-output-key.json
OUT=<VAR_TMP>/pr-base-head-whole-3
BASE_MD5=a5a89db24d59ef02dd496f92cd635b3d
HEAD_MD5=b86f30ec5071bd42b29398f738d87a84
if [ ! -f "$PROBE" ] || [ ! -f "$KEY" ]; then
  echo 'WHOLE_PAIR_ABORT missing probe or key'
  exit 6
fi
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then
  echo 'WHOLE_PAIR_ABORT output exists'
  exit 2
fi
mkdir -p "$OUT"
exec 9>><VAR_TMP>/gpu.lock.1
if ! flock -n 9; then
  echo 'WHOLE_PAIR_ABORT gpu lock held'
  exit 4
fi
printf '%s\n' pr-base-head-whole-3 >&9
ulimit -c 0
export HOME=<HOME> TMPDIR=<VAR_TMP> XDG_CACHE_HOME=<VAR_TMP>/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
export MLX_ROCM_PREFILL_CACHE_RELEASE=0 MLX_GDN_FUSE_MODEL=1
export MLX_ROCM_F32_LOGITS=0 MLX_ROCM_PACKED_WORD_OUTPUT=0
export R70_REPS=6 R70_OUTPUT_GATE=0 R70_REQUIRE_RESIDENCY=0 R446_DECODE=1
export R70_GEN_TOKENS=512 R70_WHOLE_OUTPUT_KEY="$KEY"
export R140_PROMPT_JSON=<VAR_TMP>/r453c-floor/prompts/phi4-mini.json
unset MLX_QMV_NO_WIDE MLX_ROCM_LAST_POS_LOGITS MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES MLX_ROCM_QMM_DEQUANT_CACHE_SIZE MLX_ROCM_QMM_PATH_TRACE MLX_ROCM_DEQUANT_F32_PIN
printf 'WHOLE_PAIR_START iso=%s probe_md5=%s key_md5=%s face=phi4-mini reps=6 tokens=512 output_gate=disabled\n' \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(md5sum "$PROBE" | cut -d' ' -f1)" "$(md5sum "$KEY" | cut -d' ' -f1)" | tee "$OUT/session.log"
run_arm() {
  arm=$1; tree=$2; venv=$3; expected=$4
  dir="$OUT/$arm"
  mkdir -p "$dir"
  export R70_REPO="$tree" R70_EXPECTED_SO_MD5="$expected"
  export PYTHONPATH="$tree/python:$venv/lib/python3.14/site-packages"
  export R70_BINARY_SOURCE="WHOLE_PAIR_$arm"
  printf 'WHOLE_PAIR_ARM_START arm=%s tree=%s wheel_md5=%s\n' "$arm" "$(git -C "$tree" rev-parse HEAD)" "$expected" | tee -a "$OUT/session.log"
  timeout 600 "$venv/bin/python" "$PROBE" phi4-mini "$HOME/models/Phi-4-mini-instruct-q8full" "$dir" unprofiled >"$dir/probe.log" 2>&1
  rc=$?
  printf 'WHOLE_PAIR_ARM_DONE arm=%s rc=%s\n' "$arm" "$rc" | tee -a "$OUT/session.log"
  return "$rc"
}
run_arm base "$BASE_T" "$BASE_V" "$BASE_MD5"
base_rc=$?
run_arm head "$HEAD_T" "$HEAD_V" "$HEAD_MD5"
head_rc=$?
python3 - "$OUT" "$base_rc" "$head_rc" <<'PY' | tee -a "$OUT/session.log"
import json, math, statistics, sys
from pathlib import Path
out=Path(sys.argv[1])
base_rc=int(sys.argv[2]); head_rc=int(sys.argv[3])
expected={'base':'a68409628a769bb6d9ee3f14f82cfd6a63b69f55','head':'39a50e7d70a6e6586a6f3645ed914e8bd9369250'}
expected_md5={'base':'a5a89db24d59ef02dd496f92cd635b3d','head':'b86f30ec5071bd42b29398f738d87a84'}
rows=[]; payloads={}
for arm in ('base','head'):
    p=out/arm/'phi4-mini-unprofiled.json'
    if not p.exists():
        print(f'WHOLE_PAIR_INVALID arm={arm} missing_json=true')
        rows.append(False)
        continue
    d=json.loads(p.read_text()); payloads[arm]=d
    checks={
        'valid':d.get('valid') is True,
        'complete':d.get('complete') is True,
        'stream_stable':d.get('stream_stable') is True,
        'whole_output_bank_match':d.get('whole_output_bank_match') is True,
        'tail_oracle_match':d.get('tail_oracle_match') is True,
        'tail_end_garbage':d.get('tail_end_garbage') is False,
        'repo_head':d.get('repo_head')==expected[arm],
        'wheel_md5':d.get('wheel_so_md5')==expected_md5[arm],
    }
    ok=all(checks.values())
    rows.append(ok)
    print(f'WHOLE_PAIR_JSON arm={arm} ok={ok} checks={json.dumps(checks,sort_keys=True)}')
if len(payloads)==2:
    a=payloads['base']['steady']['decode_walls_ms']
    b=payloads['head']['steady']['decode_walls_ms']
    if len(a)==len(b) and a:
        deltas=[y-x for x,y in zip(a,b)]
        sd=statistics.stdev(deltas) if len(deltas)>1 else 0.0
        three_se=3*sd/math.sqrt(len(deltas))
        print(f'WHOLE_PAIR_PAILED head_minus_base median_ms={statistics.median(deltas)} mean_ms={statistics.mean(deltas)} sample_sd_ms={sd} three_se_ms={three_se} n={len(deltas)}')
    arrays=[r['generated_token_ids'] for d in payloads.values() for r in d['reps'] if 'generated_token_ids' in r]
    print(f'WHOLE_PAIR_ARMS_FULL_STREAM_EQUAL={len({json.dumps(x) for x in arrays})==1}')
print(f'WHOLE_PAIR_RC base={base_rc} head={head_rc}')
if not all(rows) or base_rc!=0 or head_rc!=0:
    raise SystemExit(5)
print('WHOLE_PAIR_GATES_PASS both_valid=true both_whole_output_match=true both_tail_oracle_match=true')
PY
rc=$?
printf 'WHOLE_PAIR_DONE iso=%s validator_rc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$rc" | tee -a "$OUT/session.log"
exit "$rc"
