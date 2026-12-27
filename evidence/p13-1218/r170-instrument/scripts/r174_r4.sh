#!/bin/bash
set -u
ROOT=${R174_R4_ROOT:?}
REPO=${R174_R4_REPO:?}
VENV=${R174_R4_VENV:?}
DEPS=${R174_R4_DEPS:?}
PROBE=${R174_R4_PROBE:?}
MD5=${R174_R4_MD5:?}
HEAD=${R174_R4_HEAD:?}
MODEL=${R174_R4_MODEL:?}
PROMPT=${R174_R4_PROMPT:?}
CAP_S=${R174_R4_CAP_S:-180}
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
unset PYTHONPATH MLX_SDPA_NO_WMMA FA_PROFILE R140_PROMPT_JSON R141_PROMPT_JSON MLX_ROCM_R159 MLX_ROCM_RETILE_ATTENTION MLX_ROCM_QMM_FUSED_UNPACK
ulimit -c 0
if [ -e "$ROOT" ] && [ -n "$(find "$ROOT" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
  printf 'R174-ABORT output_dir_nonempty dir=%s\n' "$ROOT"
  exit 2
fi
mkdir -p "$ROOT/raw" "$ROOT/logs" "$ROOT/results"
PYROOT=$VENV/lib/python3.14/site-packages
PY=$VENV/bin/python
for path in "$PY" "$PROBE" "$PYROOT/mlx/lib/libmlx.so" "$MODEL" "$PROMPT"; do
  [ -e "$path" ] || { printf 'R174-ABORT missing=%s\n' "$path"; exit 1; }
done
[ "$(md5sum "$PYROOT/mlx/lib/libmlx.so" | cut -d' ' -f1)" = "$MD5" ] || { printf 'R174-ABORT wheel_mismatch\n'; exit 1; }
[ "$(git -C "$REPO" rev-parse HEAD)" = "$HEAD" ] || { printf 'R174-ABORT repo_head_mismatch\n'; exit 1; }
[ -z "$(git -C "$REPO" status --porcelain)" ] || { printf 'R174-ABORT repo_not_clean\n'; exit 1; }
exec 9>>$HOME/gpu.lock.1
if ! flock -n 9; then printf 'R174-ABORT gpu_lock_held\n'; exit 4; fi
printf '%s\n' 'r174-admission' >&9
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
    printf 'elapsed_s=%s\nfailed=%s\nrc=%s\nwheel_md5=%s\nsource_head=%s\ncap_s=%s\nenv_diff=%s\nbuild=false\ngpu_used=true\n' "$((done_epoch-START_EPOCH))" "$FAILED" "$rc" "$MD5" "$HEAD" "$CAP_S" "$ENV_DIFF"
  } >"$ROOT/session.env"
  log "R174-WALL-SESSION-DONE iso=$done_iso elapsed_s=$((done_epoch-START_EPOCH)) rc=$rc failed=$FAILED env_diff=$ENV_DIFF"
}
trap finish EXIT
log "R174-WALL-START iso=$START_ISO cap_s=$CAP_S wheel_md5=$MD5 head=$HEAD reps=10 fused_unpack=UNSET"
make_env() {
  flag=$1
  output=$2
  (
    cd "$REPO" || exit 1
    env -u MLX_ROCM_QMM_FUSED_UNPACK MLX_ROCM_RETILE_ATTENTION=0 MLX_ROCM_R159=1 MLX_ROCM_QMM_ROW_REUSE="$flag" PYTHONPATH="$PYROOT:$DEPS" R89_PYROOT="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE=R174_R4_ADMISSION R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=1 MLX_ROCM_QMM_PATH_TRACE=1 R141_PROMPT_JSON="$PROMPT" bash -c 'env | sort'
  ) >"$output"
}
make_env 0 "$ROOT/logs/control.env"
make_env 1 "$ROOT/logs/candidate.env"
if grep -q '^MLX_ROCM_QMM_FUSED_UNPACK=' "$ROOT/logs/control.env" "$ROOT/logs/candidate.env"; then
  log 'R174-PRE-ARM-ENV-DIFF-FAIL reason=FUSED_UNPACK_PRESENT'
  exit 2
fi
grep -v '^MLX_ROCM_QMM_ROW_REUSE=' "$ROOT/logs/control.env" >"$ROOT/logs/control.normalized.env"
grep -v '^MLX_ROCM_QMM_ROW_REUSE=' "$ROOT/logs/candidate.env" >"$ROOT/logs/candidate.normalized.env"
if diff -u "$ROOT/logs/control.normalized.env" "$ROOT/logs/candidate.normalized.env" >"$ROOT/logs/env.diff"; then
  ENV_DIFF=PASS
  log 'R174-PRE-ARM-ENV-DIFF status=PASS allowed=MLX_ROCM_QMM_ROW_REUSE control_flag=0 candidate_flag=1'
else
  ENV_DIFF=FAIL
  cat "$ROOT/logs/env.diff" >>"$ROOT/session.log"
  log 'R174-PRE-ARM-ENV-DIFF-FAIL reason=UNEXPECTED_ENV_DIFF'
  exit 2
fi
printf 'R174-ENV-FULL arm=control file=%s\n' "$ROOT/logs/control.env" >>"$ROOT/session.log"
cat "$ROOT/logs/control.env" >>"$ROOT/session.log"
printf 'R174-ENV-FULL arm=candidate file=%s\n' "$ROOT/logs/candidate.env" >>"$ROOT/session.log"
cat "$ROOT/logs/candidate.env" >>"$ROOT/session.log"
run_arm() {
  label=$1
  flag=$2
  out="$ROOT/raw/$label"
  logfile="$ROOT/logs/$label.log"
  if [ -d "$out" ] && [ -n "$(find "$out" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
    log "R174-ABORT arm_output_nonempty label=$label"
    FAILED=1
    return 2
  fi
  mkdir -p "$out"
  log "R174-WALL-ARM-START label=$label flag=MLX_ROCM_QMM_ROW_REUSE value=$flag fused_unpack=UNSET reps=10"
  (
    cd "$REPO" || exit 1
    env -u MLX_ROCM_QMM_FUSED_UNPACK MLX_ROCM_RETILE_ATTENTION=0 MLX_ROCM_R159=1 MLX_ROCM_QMM_ROW_REUSE="$flag" PYTHONPATH="$PYROOT:$DEPS" R89_PYROOT="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE=R174_R4_ADMISSION R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=1 MLX_ROCM_QMM_PATH_TRACE=1 R141_PROMPT_JSON="$PROMPT" timeout 90 "$PY" "$PROBE" phi4-mini "$MODEL" "$out" unprofiled
  ) >"$logfile" 2>&1
  rc=$?
  printf '%s\n' "$rc" >"$ROOT/results/$label.rc"
  if [ -f "$out/phi4-mini-unprofiled.json" ]; then cp "$out/phi4-mini-unprofiled.json" "$ROOT/results/$label.json"; fi
  log "R174-WALL-ARM-DONE label=$label rc=$rc"
  return "$rc"
}
json_value() {
  "$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(eval(sys.argv[2]))' "$1" "$2"
}
run_arm control 0 || { FAILED=1; exit 1; }
control_json="$ROOT/results/control.json"
if [ ! -f "$control_json" ]; then log 'R174-WALL-FAIL reason=MISSING_CONTROL_JSON'; exit 1; fi
control_median=$(json_value "$control_json" 'd.get("steady",{}).get("median_ms")')
control_stream=$(json_value "$control_json" 'd.get("output_gate",{}).get("identity_1token",{}).get("stream_sha")')
control_logits=$(json_value "$control_json" 'd.get("output_gate",{}).get("identity_8token",{}).get("logits_sha256")')
log "R174-WALL-CONTROL median_ms=$control_median stream=$control_stream logits=$control_logits"
if ! python3 - "$control_median" <<'PY'
import sys
value=float(sys.argv[1])
raise SystemExit(0 if 150.6107 <= value <= 152.2531 else 1)
PY
then
  log "R174-WALL-WALL-LABEL reason=SESSION_REPEAT_REQUIRED median_ms=$control_median band=150.6107-152.2531"
fi
[ "$control_stream" = 3cb65cad26f0a517 ] || { log 'R174-WALL-FAIL reason=CONTROL_STREAM'; exit 1; }
[ "$control_logits" = db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 ] || { log 'R174-WALL-FAIL reason=CONTROL_LOGITS'; exit 1; }
log 'R174-WALL-CONTROL-PASS'
run_arm candidate 1 || { FAILED=1; exit 1; }
candidate_json="$ROOT/results/candidate.json"
candidate_stream=$(json_value "$candidate_json" 'd.get("output_gate",{}).get("identity_1token",{}).get("stream_sha")')
candidate_logits=$(json_value "$candidate_json" 'd.get("output_gate",{}).get("identity_8token",{}).get("logits_sha256")')
log "R174-WALL-CANDIDATE stream=$candidate_stream logits=$candidate_logits"
[ "$candidate_stream" = 3cb65cad26f0a517 ] && [ "$candidate_logits" = db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 ] || { log 'R174-WALL-FAIL reason=CANDIDATE_EXACTNESS'; exit 1; }
log 'R174-WALL-PASS'

if [ "${R174_R4_ROUNDS:-1}" = 2 ]; then
  run_arm round2-candidate 1 || { FAILED=1; exit 1; }
  run_arm round2-control 0 || { FAILED=1; exit 1; }
  python3 - "$ROOT" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
def read(label):
    payload=json.loads((root/'results'/f'{label}.json').read_text())
    gate=payload.get('output_gate') or {}
    steady=payload.get('steady') or {}
    return {'label':label,'median_ms':steady.get('median_ms'),'spread_ms':steady.get('spread_ms'),'stream':(gate.get('identity_1token') or {}).get('stream_sha'),'logits':(gate.get('identity_8token') or {}).get('logits_sha256')}
rows=[read(label) for label in ('control','candidate','round2-candidate','round2-control')]
delta1=rows[0]['median_ms']-rows[1]['median_ms']
delta2=rows[3]['median_ms']-rows[2]['median_ms']
analysis={'rounds':rows,'paired_delta_round1_ms':delta1,'paired_delta_round2_ms':delta2,'funding_bar_ms':10.0,'funding_pass':min(delta1,delta2)>=10.0,'absolute_wall_graded':False,'flag_name':'MLX_ROCM_QMM_ROW_REUSE','flag_values':{'control':0,'candidate':1},'fused_unpack':'UNSET','matrix_time_status':'NOT_MEASURED_IN_UNPROFILED_WALL_RUN'}
(root/'paired-wall-analysis.json').write_text(json.dumps(analysis,indent=2,sort_keys=True)+'\n')
print(json.dumps(analysis,sort_keys=True))
PY
fi
