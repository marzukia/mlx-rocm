#!/bin/bash
set -u
ROOT=${R12_ROOT:?}
REPO=${R12_REPO:?}
VENV=${R12_VENV:?}
DEPS=${R12_DEPS:?}
PROBE=${R12_PROBE:?}
GATE=${R12_GATE:?}
MD5=${R12_MD5:?}
HEAD=${R12_HEAD:?}
MODEL=${R12_MODEL:?}
PROMPT=${R12_PROMPT:?}
CAP_S=${R12_CAP_S:-180}
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
unset PYTHONPATH MLX_SDPA_NO_WMMA FA_PROFILE R140_PROMPT_JSON R141_PROMPT_JSON MLX_ROCM_R159 MLX_ROCM_RETILE_ATTENTION MLX_ROCM_QMM_FUSED_UNPACK
ulimit -c 0
if [ -e "$ROOT" ] && [ -n "$(find "$ROOT" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
  printf 'R12-ABORT output_dir_nonempty dir=%s\n' "$ROOT"
  exit 2
fi
mkdir -p "$ROOT/raw" "$ROOT/logs" "$ROOT/results"
PYROOT=$VENV/lib/python3.14/site-packages
PY=$VENV/bin/python
for path in "$PY" "$PROBE" "$PYROOT/mlx/lib/libmlx.so" "$MODEL" "$PROMPT"; do
  [ -e "$path" ] || { printf 'R12-ABORT missing=%s\n' "$path"; exit 1; }
done
[ "$(md5sum "$PYROOT/mlx/lib/libmlx.so" | cut -d' ' -f1)" = "$MD5" ] || { printf 'R12-ABORT wheel_mismatch\n'; exit 1; }
[ "$(git -C "$REPO" rev-parse HEAD)" = "$HEAD" ] || { printf 'R12-ABORT repo_head_mismatch\n'; exit 1; }
[ -z "$(git -C "$REPO" status --porcelain)" ] || { printf 'R12-ABORT repo_not_clean\n'; exit 1; }
exec 9>>$HOME/gpu.lock.1
if ! flock -n 9; then printf 'R12-ABORT gpu_lock_held\n'; exit 4; fi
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
  log "R12-WALL-SESSION-DONE iso=$done_iso elapsed_s=$((done_epoch-START_EPOCH)) rc=$rc failed=$FAILED env_diff=$ENV_DIFF"
}
trap finish EXIT
log "R12-WALL-START iso=$START_ISO cap_s=$CAP_S wheel_md5=$MD5 head=$HEAD rounds=3 reps=10 fused_unpack=UNSET"
make_env() {
  flag=$1
  output=$2
  (
    cd "$REPO" || exit 1
    env -u MLX_ROCM_QMM_FUSED_UNPACK MLX_ROCM_RETILE_ATTENTION=0 MLX_ROCM_R159=1 MLX_ROCM_ATTENTION_KEY_TILE_128="$flag" PYTHONPATH="$PYROOT:$DEPS" R89_PYROOT="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE=R12_WALL R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=1 MLX_ROCM_QMM_PATH_TRACE=1 R141_PROMPT_JSON="$PROMPT" bash -c 'env | sort'
  ) >"$output"
}
make_env 0 "$ROOT/logs/control.env"
make_env 1 "$ROOT/logs/candidate.env"
if grep -q '^MLX_ROCM_QMM_FUSED_UNPACK=' "$ROOT/logs/control.env" "$ROOT/logs/candidate.env"; then
  log 'R12-PRE-ARM-ENV-DIFF-FAIL reason=FUSED_UNPACK_PRESENT'
  exit 2
fi
grep -v '^MLX_ROCM_ATTENTION_KEY_TILE_128=' "$ROOT/logs/control.env" >"$ROOT/logs/control.normalized.env"
grep -v '^MLX_ROCM_ATTENTION_KEY_TILE_128=' "$ROOT/logs/candidate.env" >"$ROOT/logs/candidate.normalized.env"
if diff -u "$ROOT/logs/control.normalized.env" "$ROOT/logs/candidate.normalized.env" >"$ROOT/logs/env.diff"; then
  ENV_DIFF=PASS
  log 'R12-PRE-ARM-ENV-DIFF status=PASS allowed=MLX_ROCM_ATTENTION_KEY_TILE_128 control_flag=0 candidate_flag=1'
else
  ENV_DIFF=FAIL
  cat "$ROOT/logs/env.diff" >>"$ROOT/session.log"
  log 'R12-PRE-ARM-ENV-DIFF-FAIL reason=UNEXPECTED_ENV_DIFF'
  exit 2
fi
run_arm() {
  label=$1
  flag=$2
  out="$ROOT/raw/$label"
  logfile="$ROOT/logs/$label.log"
  if [ -d "$out" ] && [ -n "$(find "$out" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
    log "R12-ABORT arm_output_nonempty label=$label"
    FAILED=1
    return 2
  fi
  mkdir -p "$out"
  log "R12-WALL-ARM-START label=$label flag=MLX_ROCM_ATTENTION_KEY_TILE_128 value=$flag fused_unpack=UNSET reps=10"
  (
    cd "$REPO" || exit 1
    env -u MLX_ROCM_QMM_FUSED_UNPACK MLX_ROCM_RETILE_ATTENTION=0 MLX_ROCM_R159=1 MLX_ROCM_ATTENTION_KEY_TILE_128="$flag" PYTHONPATH="$PYROOT:$DEPS" R89_PYROOT="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE=R12_WALL R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=1 MLX_ROCM_QMM_PATH_TRACE=1 R141_PROMPT_JSON="$PROMPT" timeout 90 "$PY" "$PROBE" phi4-mini "$MODEL" "$out" unprofiled
  ) >"$logfile" 2>&1
  rc=$?
  printf '%s\n' "$rc" >"$ROOT/results/$label.rc"
  if [ -f "$out/phi4-mini-unprofiled.json" ]; then cp "$out/phi4-mini-unprofiled.json" "$ROOT/results/$label.json"; fi
  log "R12-WALL-ARM-DONE label=$label rc=$rc"
  if [ "$rc" -ne 0 ]; then return "$rc"; fi
  if [ "$flag" = 1 ]; then
    python3 "$GATE" --arm-log "$logfile" --require-route attention-key128 --output "$ROOT/route-$label.json" >"$ROOT/logs/route-$label.stdout" || return 1
  fi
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
    print('R12-ARM-EXACTNESS-FAIL ' + json.dumps({'label': label, 'problems': problems}, sort_keys=True))
    raise SystemExit(1)
print('R12-ARM-EXACTNESS-PASS ' + json.dumps({'label': label, 'median_ms': (payload.get('steady') or {}).get('median_ms')}, sort_keys=True))
PY
}
run_arm round1-control 0 || { FAILED=1; exit 1; }
run_arm round1-candidate 1 || { FAILED=1; exit 1; }
run_arm round2-candidate 1 || { FAILED=1; exit 1; }
run_arm round2-control 0 || { FAILED=1; exit 1; }
run_arm round3-control 0 || { FAILED=1; exit 1; }
run_arm round3-candidate 1 || { FAILED=1; exit 1; }
python3 - "$ROOT" <<'PY'
import json
import statistics
import sys
from pathlib import Path
root = Path(sys.argv[1])
labels = ['round1-control', 'round1-candidate', 'round2-candidate', 'round2-control', 'round3-control', 'round3-candidate']
rows = []
for label in labels:
    payload = json.loads((root / 'results' / f'{label}.json').read_text())
    gate = payload.get('output_gate') or {}
    steady = payload.get('steady') or {}
    rows.append({
        'label': label,
        'flag': 0 if label.endswith('control') else 1,
        'median_ms': steady.get('median_ms'),
        'spread_ms': steady.get('spread_ms'),
        'n': steady.get('n'),
        'stream_1token': (gate.get('identity_1token') or {}).get('stream_sha'),
        'stream_8token': (gate.get('identity_8token') or {}).get('stream_sha'),
        'logits': (gate.get('identity_8token') or {}).get('logits_sha256'),
    })
by_label = {row['label']: row for row in rows}
pairs = [
    ('round1', by_label['round1-control']['median_ms'] - by_label['round1-candidate']['median_ms']),
    ('round2', by_label['round2-control']['median_ms'] - by_label['round2-candidate']['median_ms']),
    ('round3', by_label['round3-control']['median_ms'] - by_label['round3-candidate']['median_ms']),
]
control_values = [row['median_ms'] for row in rows if row['flag'] == 0]
session_valid = all(142.8754 <= value <= 148.7583 for value in control_values)
median_saving = statistics.median(value for _, value in pairs)
no_round_worse = all(value >= -2.0 for _, value in pairs)
funding_pass = median_saving >= 8.0 and no_round_worse
analysis = {
    'method': 'three rotated rounds; one arm per process; per-arm median of steady reps; paired saving = control median - candidate median',
    'rounds': rows,
    'paired_savings': [{'round': name, 'saving_ms': value} for name, value in pairs],
    'median_paired_saving_ms': median_saving,
    'minimum_paired_saving_ms': min(value for _, value in pairs),
    'control_band_ms': [142.8754, 148.7583],
    'session_valid': session_valid,
    'funding_bar_ms': 8.0,
    'no_round_worse_than_ms': -2.0,
    'funding_pass': funding_pass,
    'wall_gate_pass': session_valid and funding_pass,
    'attention_class_bar_ms': 20.0,
    'flag_name': 'MLX_ROCM_ATTENTION_KEY_TILE_128',
    'flag_values': {'control': 0, 'candidate': 1},
    'fused_unpack': 'UNSET',
    'matrix_time_status': 'NOT_MEASURED_IN_UNPROFILED_WALL_RUN',
}
(root / 'paired-wall-analysis.json').write_text(json.dumps(analysis, indent=2, sort_keys=True) + '\n')
print(json.dumps({k: analysis[k] for k in ('median_paired_saving_ms', 'minimum_paired_saving_ms', 'session_valid', 'funding_pass', 'wall_gate_pass')}, sort_keys=True))
raise SystemExit(0 if analysis['wall_gate_pass'] else 1)
PY
rc=$?
if [ "$rc" -eq 0 ]; then
  log 'R12-WALL-PASS'
else
  FAILED=1
  log 'R12-WALL-FAIL reason=PAIRED_WALL_BAR_OR_SESSION_VALIDITY'
  exit "$rc"
fi
