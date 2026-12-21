#!/bin/bash
set -u
ROOT=${R174_R1_ROOT:?}
REPO=${R174_R1_REPO:?}
VENV=${R174_R1_VENV:?}
DEPS=${R174_R1_DEPS:?}
PROBE=${R174_R1_PROBE:?}
MD5=${R174_R1_MD5:?}
HEAD=${R174_R1_HEAD:?}
MODEL=${R174_R1_MODEL:?}
PROMPT=${R174_R1_PROMPT:?}
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
unset PYTHONPATH MLX_SDPA_NO_WMMA FA_PROFILE R140_PROMPT_JSON R141_PROMPT_JSON MLX_ROCM_R159 MLX_ROCM_RETILE_ATTENTION MLX_ROCM_QMM_FUSED_UNPACK MLX_ROCM_QMM_ROW_REUSE
ulimit -c 0
if [ -e "$ROOT" ] && [ -n "$(find "$ROOT" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
  printf 'R174-R1-ABORT output_dir_nonempty dir=%s\n' "$ROOT"
  exit 2
fi
mkdir -p "$ROOT/results"
PYROOT=$VENV/lib/python3.14/site-packages
PY=$VENV/bin/python
[ "$(md5sum "$PYROOT/mlx/lib/libmlx.so" | cut -d' ' -f1)" = "$MD5" ] || { printf 'R174-R1-ABORT wheel_mismatch\n'; exit 1; }
[ "$(git -C "$REPO" rev-parse HEAD)" = "$HEAD" ] || { printf 'R174-R1-ABORT repo_head_mismatch\n'; exit 1; }
[ -z "$(git -C "$REPO" status --porcelain)" ] || { printf 'R174-R1-ABORT repo_not_clean\n'; exit 1; }
exec 9>>$HOME/gpu.lock.1
if ! flock -n 9; then printf 'R174-R1-ABORT gpu_lock_held\n'; exit 4; fi
printf '%s\n' 'r174-r1-control' >&9
START_EPOCH=$(date +%s)
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
FAILED=0
log() { printf '%s\n' "$*" | tee -a "$ROOT/session.log"; }
finish() {
  rc=$?
  [ "$rc" -eq 0 ] || FAILED=1
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  done_epoch=$(date +%s)
  {
    printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\n' "$START_ISO" "$START_EPOCH" "$done_iso" "$done_epoch"
    printf 'elapsed_s=%s\nfailed=%s\nrc=%s\nwheel_md5=%s\nsource_head=%s\nreps=10\nidle_gap_s=%s\nbuild=false\ngpu_used=true\n' "$((done_epoch-START_EPOCH))" "$FAILED" "$rc" "$MD5" "$HEAD" "${R1_IDLE_GAP_S:-120}"
  } >"$ROOT/session.env"
  log "R174-R1-SESSION-DONE iso=$done_iso elapsed_s=$((done_epoch-START_EPOCH)) rc=$rc failed=$FAILED"
}
trap finish EXIT
log "R174-R1-START iso=$START_ISO wheel_md5=$MD5 head=$HEAD processes=3 reps=10 idle_gap_s=${R1_IDLE_GAP_S:-120} flag=MLX_ROCM_QMM_ROW_REUSE value=UNSET fused_unpack=UNSET"
json_value() {
  "$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(eval(sys.argv[2]))' "$1" "$2"
}
for run in 1 2 3; do
  if [ "$run" -gt 1 ]; then sleep "${R1_IDLE_GAP_S:-120}"; fi
  out="$ROOT/run$run"
  logfile="$ROOT/run$run.log"
  mkdir -p "$out"
  log "R174-R1-ARM-START run=$run flag=MLX_ROCM_QMM_ROW_REUSE value=UNSET fused_unpack=UNSET reps=10"
  (
    cd "$REPO" || exit 1
    env -u MLX_ROCM_QMM_FUSED_UNPACK -u MLX_ROCM_QMM_ROW_REUSE MLX_ROCM_RETILE_ATTENTION=0 MLX_ROCM_R159=1 PYTHONPATH="$PYROOT:$DEPS" R89_PYROOT="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE=R174_R1_CONTROL R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=1 MLX_ROCM_QMM_PATH_TRACE=1 R141_PROMPT_JSON="$PROMPT" timeout 90 "$PY" "$PROBE" phi4-mini "$MODEL" "$out" unprofiled
  ) >"$logfile" 2>&1
  rc=$?
  printf '%s\n' "$rc" >"$ROOT/results/run$run.rc"
  if [ -f "$out/phi4-mini-unprofiled.json" ]; then cp "$out/phi4-mini-unprofiled.json" "$ROOT/results/run$run.json"; fi
  [ "$rc" -eq 0 ] || FAILED=1
  if [ -f "$ROOT/results/run$run.json" ]; then
    median=$(json_value "$ROOT/results/run$run.json" 'd.get("steady",{}).get("median_ms")')
    stream=$(json_value "$ROOT/results/run$run.json" 'd.get("output_gate",{}).get("identity_1token",{}).get("stream_sha")')
    logits=$(json_value "$ROOT/results/run$run.json" 'd.get("output_gate",{}).get("identity_8token",{}).get("logits_sha256")')
    log "R174-R1-ARM-DONE run=$run rc=$rc median_ms=$median stream=$stream logits=$logits"
  else
    log "R174-R1-ARM-DONE run=$run rc=$rc result=MISSING"
  fi
done
python3 - "$ROOT" <<'PY' || exit 1
import json,statistics,sys
from pathlib import Path
root=Path(sys.argv[1])
rows=[]
for run in (1,2,3):
    payload=json.loads((root/'results'/f'run{run}.json').read_text())
    gate=payload.get('output_gate') or {}
    steady=payload.get('steady') or {}
    rows.append({'run':run,'median_ms':steady.get('median_ms'),'spread_ms':steady.get('spread_ms'),'stream':(gate.get('identity_1token') or {}).get('stream_sha'),'logits':(gate.get('identity_8token') or {}).get('logits_sha256')})
medians=[row['median_ms'] for row in rows]
spread=max(medians)-min(medians) if all(value is not None for value in medians) else None
all_below_148=all(value is not None and value < 148 for value in medians)
straddles_148=min(medians) < 148 < max(medians) if all(value is not None for value in medians) else False
if spread is not None and spread <= 1.5 and all_below_148:
    verdict='RULER_SHIFT_FINDING_BAND_REDERIVE_REQUIRED'
elif (spread is not None and spread > 3.0) or straddles_148:
    verdict='SESSION_STATE_CONFIRMED_NO_RATE_CLAIM'
else:
    verdict='UNJUDGED'
band={'n':len(medians),'range_min_ms':min(medians),'range_max_ms':max(medians),'median_ms':statistics.median(medians)} if all(value is not None for value in medians) else None
analysis={'rows':rows,'spread_ms':spread,'within_1_5_ms':spread is not None and spread<=1.5,'all_below_148':all_below_148,'straddles_148':straddles_148,'session_state_spread_over_3_ms':spread is not None and spread>3.0,'verdict':verdict,'band_re_derived':band}
(root/'analysis.json').write_text(json.dumps(analysis,indent=2,sort_keys=True)+'\n')
print(json.dumps(analysis,sort_keys=True))
PY
