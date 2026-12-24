#!/bin/bash
set -u
ROOT=${R20_WALL_ROOT:?}
REPO=${R20_WALL_REPO:?}
VENV=${R20_WALL_VENV:?}
DEPS=${R20_WALL_DEPS:?}
PROBE=${R20_WALL_PROBE:?}
GATE=${R20_WALL_GATE:?}
LAYOUT=${R20_WALL_LAYOUT:?}
MD5=${R20_WALL_MD5:?}
HEAD=${R20_WALL_HEAD:?}
MODEL=${R20_WALL_MODEL:?}
PROMPT=${R20_WALL_PROMPT:?}
CAP_S=${R20_WALL_CAP_S:-600}
export R20_WALL_CANDIDATE_SPLIT=${R20_WALL_CANDIDATE_SPLIT:-2}
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
unset PYTHONPATH MLX_SDPA_NO_WMMA FA_PROFILE R140_PROMPT_JSON R141_PROMPT_JSON MLX_ROCM_R159 MLX_ROCM_RETILE_ATTENTION MLX_ROCM_QMM_FUSED_UNPACK MLX_ROCM_ATTENTION_SPLIT_KEY MLX_ROCM_ATTENTION_KEY_TILE_128 MLX_ROCM_ATTENTION_M128
ulimit -c 0
if [ -e "$ROOT" ] && [ -n "$(find "$ROOT" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
  printf 'R20-WALL-ABORT output_dir_nonempty dir=%s\n' "$ROOT"
  exit 2
fi
mkdir -p "$ROOT/raw" "$ROOT/logs" "$ROOT/results"
PYROOT=$VENV/lib/python3.14/site-packages
PY=$VENV/bin/python
for path in "$PY" "$PROBE" "$PYROOT/mlx/lib/libmlx.so" "$MODEL" "$PROMPT"; do
  [ -e "$path" ] || { printf 'R20-WALL-ABORT missing=%s\n' "$path"; exit 1; }
done
[ "$(md5sum "$PYROOT/mlx/lib/libmlx.so" | cut -d' ' -f1)" = "$MD5" ] || { printf 'R20-WALL-ABORT wheel_mismatch\n'; exit 1; }
[ "$(git -C "$REPO" rev-parse HEAD)" = "$HEAD" ] || { printf 'R20-WALL-ABORT repo_head_mismatch\n'; exit 1; }
[ -z "$(git -C "$REPO" status --porcelain)" ] || { printf 'R20-WALL-ABORT repo_not_clean\n'; exit 1; }
exec 9>>$HOME/gpu.lock.1
if ! flock -n 9; then printf 'R20-WALL-ABORT gpu_lock_held\n'; exit 4; fi
printf '%s\n' 'r12-paired-wall' >&9
START_EPOCH=$(date +%s)
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
FAILED=0
ENV_DIFF=NOT_RUN
log() { printf '%s\n' "$*" | tee -a "$ROOT/session.log"; }
finish() {
  rc=$?
  flock -u 9 2>/dev/null || true
  [ "$rc" -eq 0 ] || FAILED=1
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  done_epoch=$(date +%s)
  {
    printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\n' "$START_ISO" "$START_EPOCH" "$done_iso" "$done_epoch"
    printf 'elapsed_s=%s\nfailed=%s\nrc=%s\nwheel_md5=%s\nsource_head=%s\ncap_s=%s\nenv_diff=%s\nbuild=false\ngpu_used=true\n' "$((done_epoch-START_EPOCH))" "$FAILED" "$rc" "$MD5" "$HEAD" "$CAP_S" "$ENV_DIFF"
  } >"$ROOT/session.env"
  log "R20-WALL-SESSION-DONE iso=$done_iso elapsed_s=$((done_epoch-START_EPOCH)) rc=$rc failed=$FAILED env_diff=$ENV_DIFF"
}
trap finish EXIT
log "R20-WALL-START iso=$START_ISO cap_s=$CAP_S wheel_md5=$MD5 head=$HEAD rounds=4 reps=10 fused_unpack=UNSET"
make_env() {
  flag=$1
  output=$2
  (
    cd "$REPO" || exit 1
    env -u MLX_ROCM_QMM_FUSED_UNPACK MLX_ROCM_RETILE_ATTENTION=0 MLX_ROCM_R159=1 MLX_ROCM_ATTENTION_KEY_TILE_128=0 MLX_ROCM_ATTENTION_M128=0 MLX_ROCM_ATTENTION_SPLIT_KEY="$flag" PYTHONPATH="$PYROOT:$DEPS" R89_PYROOT="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE=R20_WALL R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=1 MLX_ROCM_QMM_PATH_TRACE=1 R141_PROMPT_JSON="$PROMPT" bash -c 'env | sort'
  ) >"$output"
}
make_env 1 "$ROOT/logs/control.env"
make_env "$R20_WALL_CANDIDATE_SPLIT" "$ROOT/logs/candidate.env"
if grep -q '^MLX_ROCM_QMM_FUSED_UNPACK=' "$ROOT/logs/control.env" "$ROOT/logs/candidate.env"; then
  log 'R20-WALL-PRE-ARM-ENV-DIFF-FAIL reason=FUSED_UNPACK_PRESENT'
  exit 2
fi
grep -v '^MLX_ROCM_ATTENTION_SPLIT_KEY=' "$ROOT/logs/control.env" >"$ROOT/logs/control.normalized.env"
grep -v '^MLX_ROCM_ATTENTION_SPLIT_KEY=' "$ROOT/logs/candidate.env" >"$ROOT/logs/candidate.normalized.env"
if diff -u "$ROOT/logs/control.normalized.env" "$ROOT/logs/candidate.normalized.env" >"$ROOT/logs/env.diff"; then
  ENV_DIFF=PASS
  log "R20-WALL-PRE-ARM-ENV-DIFF status=PASS allowed=MLX_ROCM_ATTENTION_SPLIT_KEY control_flag=1 candidate_flag=$R20_WALL_CANDIDATE_SPLIT"
else
  ENV_DIFF=FAIL
  cat "$ROOT/logs/env.diff" >>"$ROOT/session.log"
  log 'R20-WALL-PRE-ARM-ENV-DIFF-FAIL reason=UNEXPECTED_ENV_DIFF'
  exit 2
fi
run_arm() {
  label=$1
  flag=$2
  out="$ROOT/raw/$label"
  logfile="$ROOT/logs/$label.log"
  if [ -d "$out" ] && [ -n "$(find "$out" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
    log "R20-WALL-ABORT arm_output_nonempty label=$label"
    FAILED=1
    return 2
  fi
  mkdir -p "$out"
  log "R20-WALL-ARM-START label=$label flag=MLX_ROCM_ATTENTION_SPLIT_KEY value=$flag fused_unpack=UNSET reps=10"
  (
    cd "$REPO" || exit 1
    env -u MLX_ROCM_QMM_FUSED_UNPACK MLX_ROCM_RETILE_ATTENTION=0 MLX_ROCM_R159=1 MLX_ROCM_ATTENTION_KEY_TILE_128=0 MLX_ROCM_ATTENTION_M128=0 MLX_ROCM_ATTENTION_SPLIT_KEY="$flag" PYTHONPATH="$PYROOT:$DEPS" R89_PYROOT="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE=R20_WALL R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=1 MLX_ROCM_QMM_PATH_TRACE=1 R141_PROMPT_JSON="$PROMPT" timeout 90 "$PY" "$PROBE" phi4-mini "$MODEL" "$out" unprofiled
  ) >"$logfile" 2>&1
  rc=$?
  printf '%s\n' "$rc" >"$ROOT/results/$label.rc"
  if [ -f "$out/phi4-mini-unprofiled.json" ]; then cp "$out/phi4-mini-unprofiled.json" "$ROOT/results/$label.json"; fi
  log "R20-WALL-ARM-DONE label=$label rc=$rc"
  if [ "$rc" -ne 0 ]; then return "$rc"; fi
  if [ "$flag" != 1 ]; then
    python3 "$GATE" --arm-log "$logfile" --require-route attention-split-key --output "$ROOT/route-$label.json" >"$ROOT/logs/route-$label.stdout" || return 1
  fi
  if [ "${R20_WALL_DEFER_EXACTNESS:-0}" != 1 ]; then
  "$PY" - "$ROOT/results/$label.json" "$label" <<'PY'
import json
import sys
path, label = sys.argv[1:]
with open(path) as handle:
    payload = json.load(handle)
gate = payload.get('output_gate') or {}
one = gate.get('identity_1token') or {}
eight = gate.get('identity_8token') or {}
expected_one = '3cb65cad26f0a517'
expected_eight = 'adc48af7fc0a03dc'
expected_logits = 'db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4'
problems = []
if payload.get('valid') is not True or payload.get('complete') is not True:
    problems.append('invalid_or_incomplete')
if one.get('stream_sha') != expected_one:
    problems.append('identity_1token_stream')
if eight.get('stream_sha') != expected_eight:
    problems.append('identity_8token_stream')
if eight.get('logits_sha256') != expected_logits:
    problems.append('identity_8token_logits')
if problems:
    print('R20-WALL-ARM-EXACTNESS-FAIL ' + json.dumps({'label': label, 'problems': problems}, sort_keys=True))
    raise SystemExit(1)
print('R20-WALL-ARM-EXACTNESS-PASS ' + json.dumps({'label': label, 'median_ms': (payload.get('steady') or {}).get('median_ms')}, sort_keys=True))
PY
  fi
}
R20_WALL_DEFER_EXACTNESS=1
run_arm round1-control 1 || { FAILED=1; exit 1; }
run_arm round1-candidate "$R20_WALL_CANDIDATE_SPLIT" || { FAILED=1; exit 1; }
unset R20_WALL_DEFER_EXACTNESS
if [ "${R20_WALL_LAYOUT_GATE:-0}" = 1 ]; then
  python3 "$LAYOUT" --control-log "$ROOT/logs/round1-control.log" --candidate-log "$ROOT/logs/round1-candidate.log" --output "$ROOT/layout-gate.json" --split-count "$R20_WALL_CANDIDATE_SPLIT" --expected-workgroups "$((384 * R20_WALL_CANDIDATE_SPLIT))" || exit 1
  python3 - "$ROOT" <<'PY' || exit 1
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])
problems = []
arms = {}
for label in ('round1-control', 'round1-candidate'):
    payload = json.loads((root / 'results' / f'{label}.json').read_text())
    gate = payload.get('output_gate') or {}
    one = gate.get('identity_1token') or {}
    eight = gate.get('identity_8token') or {}
    expected = {
        'identity_1token_stream': '3cb65cad26f0a517',
        'identity_8token_stream': 'adc48af7fc0a03dc',
        'identity_8token_logits': 'db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4',
    }
    actual = {
        'identity_1token_stream': one.get('stream_sha'),
        'identity_8token_stream': eight.get('stream_sha'),
        'identity_8token_logits': eight.get('logits_sha256'),
    }
    arm_problems = [name for name, value in expected.items() if actual[name] != value]
    if payload.get('valid') is not True or payload.get('complete') is not True:
        arm_problems.append('invalid_or_incomplete')
    arms[label] = {'pass': not arm_problems, 'problems': arm_problems, 'digests': actual}
    problems.extend(f'{label}:{name}' for name in arm_problems)
result = {'pass': not problems, 'problems': problems, 'arms': arms}
(root / 'exactness-gate.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
print(json.dumps(result, sort_keys=True))
if problems:
    raise SystemExit(1)
PY

fi
if [ "${R20_WALL_ADMISSION_ONLY:-0}" = 1 ]; then
  log 'R20-ADMISSION-PASS'
  exit 0
fi
run_arm round2-candidate "$R20_WALL_CANDIDATE_SPLIT" || { FAILED=1; exit 1; }
run_arm round2-control 1 || { FAILED=1; exit 1; }
run_arm round3-control 1 || { FAILED=1; exit 1; }
run_arm round3-candidate "$R20_WALL_CANDIDATE_SPLIT" || { FAILED=1; exit 1; }
run_arm round4-candidate "$R20_WALL_CANDIDATE_SPLIT" || { FAILED=1; exit 1; }
run_arm round4-control 1 || { FAILED=1; exit 1; }
python3 - "$ROOT" <<'PY'
import json
import os
import statistics
import sys
from pathlib import Path
root = Path(sys.argv[1])
labels = ['round1-control', 'round1-candidate', 'round2-candidate', 'round2-control', 'round3-control', 'round3-candidate', 'round4-candidate', 'round4-control']
rows = []
for label in labels:
    payload = json.loads((root / 'results' / f'{label}.json').read_text())
    gate = payload.get('output_gate') or {}
    steady = payload.get('steady') or {}
    rows.append({'label': label, 'flag': 1 if label.endswith('control') else int(os.environ.get('R20_WALL_CANDIDATE_SPLIT', '2')), 'median_ms': steady.get('median_ms'), 'spread_ms': steady.get('spread_ms'), 'n': steady.get('n'), 'stream_1token': (gate.get('identity_1token') or {}).get('stream_sha'), 'stream_8token': (gate.get('identity_8token') or {}).get('stream_sha'), 'logits': (gate.get('identity_8token') or {}).get('logits_sha256')})
by_label = {row['label']: row for row in rows}
pairs = []
for round_name, control, candidate in [('round1', 'round1-control', 'round1-candidate'), ('round2', 'round2-control', 'round2-candidate'), ('round3', 'round3-control', 'round3-candidate'), ('round4', 'round4-control', 'round4-candidate')]:
    pairs.append({'round': round_name, 'control': control, 'candidate': candidate, 'saving_ms': by_label[control]['median_ms'] - by_label[candidate]['median_ms']})
position_terms = {}
for arm in ('control', 'candidate'):
    first_labels = {'control': ['round1-control', 'round3-control'], 'candidate': ['round2-candidate', 'round4-candidate']}[arm]
    second_labels = {'control': ['round2-control', 'round4-control'], 'candidate': ['round1-candidate', 'round3-candidate']}[arm]
    first = [by_label[label]['median_ms'] for label in first_labels]
    second = [by_label[label]['median_ms'] for label in second_labels]
    position_terms[arm] = {'first_mean_ms': statistics.mean(first), 'second_mean_ms': statistics.mean(second), 'first_minus_second_ms': statistics.mean(first) - statistics.mean(second)}
savings = [pair['saving_ms'] for pair in pairs]
median_saving = statistics.median(savings)
wall_pass = median_saving >= 8.0 and min(savings) >= -2.0
analysis = {'method': 'four balanced unprofiled rounds; one arm per process; paired saving = control median - candidate median; position term = first-arm mean - second-arm mean', 'rounds': rows, 'paired_deltas': pairs, 'median_paired_saving_ms': median_saving, 'paired_saving_spread_ms': max(savings) - min(savings), 'position_terms': position_terms, 'funding_bar_ms': 8.0, 'no_round_worse_than_ms': -2.0, 'wall_gate_pass': wall_pass, 'flag_name': 'MLX_ROCM_ATTENTION_SPLIT_KEY', 'flag_values': {'control': 1, 'candidate': int(os.environ.get('R20_WALL_CANDIDATE_SPLIT', '2'))}, 'fused_unpack': 'UNSET'}
(root / 'paired-wall-analysis.json').write_text(json.dumps(analysis, indent=2, sort_keys=True) + '\n')
print(json.dumps({k: analysis[k] for k in ('median_paired_saving_ms', 'paired_saving_spread_ms', 'position_terms', 'wall_gate_pass')}, sort_keys=True))
raise SystemExit(0 if wall_pass else 1)
PY
rc=$?
if [ "$rc" -eq 0 ]; then
  log 'R20-WALL-PASS'
else
  FAILED=1
  log 'R20-WALL-FAIL reason=PAIRED_WALL_BAR'
  exit "$rc"
fi
