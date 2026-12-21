#!/bin/bash
set -u
ROOT=${R14_PROFILE_ROOT:?}
REPO=${R14_PROFILE_REPO:?}
VENV=${R14_PROFILE_VENV:?}
DEPS=${R14_PROFILE_DEPS:?}
PROBE=${R14_PROFILE_PROBE:?}
PROFILER=${R14_PROFILE_PROFILER:?}
AUDIT=${R14_PROFILE_AUDIT:?}
GATE=${R14_PROFILE_GATE:?}
COMPARE=${R14_PROFILE_COMPARE:?}
MD5=${R14_PROFILE_MD5:?}
HEAD=${R14_PROFILE_HEAD:?}
MODEL=${R14_PROFILE_MODEL:?}
PROMPT=${R14_PROFILE_PROMPT:?}
FUSED_UNPACK=UNSET
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
unset PYTHONPATH MLX_SDPA_NO_WMMA FA_PROFILE R140_PROMPT_JSON R141_PROMPT_JSON MLX_ROCM_R159 MLX_ROCM_RETILE_ATTENTION MLX_ROCM_QMM_FUSED_UNPACK
ulimit -c 0
if [ -e "$ROOT" ] && [ -n "$(find "$ROOT" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
  printf 'R14-MECH-ABORT output_dir_nonempty dir=%s\n' "$ROOT"
  exit 2
fi
mkdir -p "$ROOT/logs" "$ROOT/results" "$ROOT/traces"
PYROOT=$VENV/lib/python3.14/site-packages
PY=$VENV/bin/python
[ "$(md5sum "$PYROOT/mlx/lib/libmlx.so" | cut -d' ' -f1)" = "$MD5" ] || { printf 'R14-MECH-ABORT wheel_mismatch\n'; exit 1; }
[ "$(git -C "$REPO" rev-parse HEAD)" = "$HEAD" ] || { printf 'R14-MECH-ABORT repo_head_mismatch\n'; exit 1; }
[ -z "$(git -C "$REPO" status --porcelain)" ] || { printf 'R14-MECH-ABORT repo_not_clean\n'; exit 1; }
exec 9>>$HOME/gpu.lock.1
if ! flock -n 9; then printf 'R14-MECH-ABORT gpu_lock_held\n'; exit 4; fi
printf '%s\n' 'r174-r3-mechanism' >&9
START_EPOCH=$(date +%s)
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
FAILED=0
ENV_DIFF=NOT_RUN
log() { printf '%s\n' "$*" | tee -a "$ROOT/session.log"; }
finish() {
  rc=$?
  [ "$rc" -eq 0 ] || FAILED=1
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  done_epoch=$(date +%s)
  {
    printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\n' "$START_ISO" "$START_EPOCH" "$done_iso" "$done_epoch"
    printf 'elapsed_s=%s\nfailed=%s\nrc=%s\nwheel_md5=%s\nsource_head=%s\nenv_diff=%s\nbuild=false\ngpu_used=true\n' "$((done_epoch-START_EPOCH))" "$FAILED" "$rc" "$MD5" "$HEAD" "$ENV_DIFF"
  } >"$ROOT/session.env"
  log "R14-MECH-SESSION-DONE iso=$done_iso elapsed_s=$((done_epoch-START_EPOCH)) rc=$rc failed=$FAILED env_diff=$ENV_DIFF"
}
trap finish EXIT
log "R14-MECH-START iso=$START_ISO wheel_md5=$MD5 head=$HEAD profiler=$PROFILER fused_unpack=$FUSED_UNPACK"
make_env() {
  flag=$1
  output=$2
  (
    cd "$REPO" || exit 1
    env -u MLX_ROCM_QMM_FUSED_UNPACK MLX_ROCM_RETILE_ATTENTION=0 MLX_ROCM_R159=1 MLX_ROCM_ATTENTION_KEY_TILE_128="$flag" PYTHONPATH="$PYROOT:$DEPS" R89_PYROOT="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE=R14_PROFILE R70_REQUIRE_RESIDENCY=1 R70_REPS=2 R70_OUTPUT_GATE=1 MLX_ROCM_QMM_PATH_TRACE=1 R141_PROMPT_JSON="$PROMPT" bash -c 'env | sort'
  ) >"$output"
}
make_env 0 "$ROOT/logs/control.env"
make_env 1 "$ROOT/logs/candidate.env"
grep -v '^MLX_ROCM_ATTENTION_KEY_TILE_128=' "$ROOT/logs/control.env" >"$ROOT/logs/control.normalized.env"
grep -v '^MLX_ROCM_ATTENTION_KEY_TILE_128=' "$ROOT/logs/candidate.env" >"$ROOT/logs/candidate.normalized.env"
if grep -q '^MLX_ROCM_QMM_FUSED_UNPACK=' "$ROOT/logs/control.env" "$ROOT/logs/candidate.env"; then
  log 'R14-PRE-ARM-ENV-DIFF-FAIL reason=FUSED_UNPACK_PRESENT'; exit 2
fi
if diff -u "$ROOT/logs/control.normalized.env" "$ROOT/logs/candidate.normalized.env" >"$ROOT/logs/env.diff"; then
  ENV_DIFF=PASS
  log 'R14-PRE-ARM-ENV-DIFF status=PASS allowed=MLX_ROCM_ATTENTION_KEY_TILE_128 control_flag=0 candidate_flag=1'
else
  ENV_DIFF=FAIL; cat "$ROOT/logs/env.diff" >>"$ROOT/session.log"; log 'R14-PRE-ARM-ENV-DIFF-FAIL reason=UNEXPECTED_ENV_DIFF'; exit 2
fi
run_arm() {
  label=$1
  flag=$2
  trace="$ROOT/traces/$label"
  mkdir -p "$trace"
  log "R14-MECH-ARM-START label=$label flag=MLX_ROCM_ATTENTION_KEY_TILE_128 value=$flag fused_unpack=$FUSED_UNPACK reps=2"
  (
    cd "$REPO" || exit 1
    timeout -k 5 90 "$PROFILER" --pmc OccupancyPercent MeanOccupancyPerCU --kernel-trace -d "$trace" -f csv -- env -u MLX_ROCM_QMM_FUSED_UNPACK MLX_ROCM_RETILE_ATTENTION=0 MLX_ROCM_R159=1 MLX_ROCM_ATTENTION_KEY_TILE_128="$flag" PYTHONPATH="$PYROOT:$DEPS" R89_PYROOT="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE=R14_PROFILE R70_REQUIRE_RESIDENCY=1 R70_REPS=2 R70_OUTPUT_GATE=1 MLX_ROCM_QMM_PATH_TRACE=1 R141_PROMPT_JSON="$PROMPT" "$PY" "$PROBE" phi4-mini "$MODEL" "$ROOT/raw-$label" unprofiled
  ) >"$ROOT/logs/$label.log" 2>&1
  rc=$?
  if [ -d "$REPO/.rocprofv3" ]; then mv "$REPO/.rocprofv3" "$ROOT/profiler-cache-$label"; fi
  printf '%s\n' "$rc" >"$ROOT/results/$label.rc"
  rows=$("$PY" -c 'import sys; from pathlib import Path; root=Path(sys.argv[1]); print(sum(max(0,sum(1 for _ in f.open(errors="replace"))-1) for f in root.rglob("*_kernel_trace.csv")))' "$trace")
  log "R14-PROFILE-ROW-COUNT label=$label rows=$rows rc=$rc"
  if [ "$rc" -ne 0 ] || [ "$rows" -eq 0 ]; then
    log "R14-PROFILE-ABORT label=$label reason=ZERO_TRACE_ROWS_OR_PROFILER_RC"
    FAILED=1
    return 1
  fi
  python3 "$AUDIT" --raw "$ROOT/raw-$label/phi4-mini-unprofiled.json" --trace "$trace" --output "$ROOT/analysis-$label.json" >"$ROOT/logs/$label.rollup.log" || return 1
  cat "$ROOT/logs/$label.rollup.log" >>"$ROOT/logs/$label.log"
  log "R14-PROFILE-OK label=$label rows=$rows"
  return 0
}
run_arm control 0 || exit 1
run_arm candidate 1 || exit 1
python3 "$GATE" --arm-log "$ROOT/logs/candidate.log" --require-route attention-key128 --output "$ROOT/route-presence.json" >"$ROOT/logs/route-presence.stdout" || exit 1
python3 - "$ROOT" <<'PY'
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])
expected = {
    'one': '3cb65cad26f0a517',
    'eight': 'adc48af7fc0a03dc',
    'logits': 'db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4',
}
for label in ('control', 'candidate'):
    path = root / f'raw-{label}' / 'phi4-mini-unprofiled.json'
    payload = json.loads(path.read_text())
    gate = payload.get('output_gate') or {}
    one = gate.get('identity_1token') or {}
    eight = gate.get('identity_8token') or {}
    actual = (one.get('stream_sha'), eight.get('stream_sha'), eight.get('logits_sha256'))
    wanted = (expected['one'], expected['eight'], expected['logits'])
    if payload.get('valid') is not True or payload.get('complete') is not True or actual != wanted:
        print('R14-ADMISSION-EXACTNESS-FAIL ' + json.dumps({'label': label, 'actual': actual, 'wanted': wanted}, sort_keys=True))
        raise SystemExit(1)
print('R14-ADMISSION-EXACTNESS-PASS')
PY
python3 "$COMPARE" --control "$ROOT/analysis-control.json" --candidate "$ROOT/analysis-candidate.json" --control-log "$ROOT/logs/control.log" --candidate-log "$ROOT/logs/candidate.log" --output "$ROOT/mechanism-analysis.json"
log 'R14-MECH-PROFILE-PASS'
