#!/bin/bash
set -u
ROOT=${R11_ROOT:?}
REPO=${R11_REPO:?}
VENV=${R11_VENV:?}
DEPS=${R11_DEPS:?}
PROBE=${R11_PROBE:?}
GATE=${R11_GATE:?}
MD5=${R11_MD5:?}
HEAD=${R11_HEAD:?}
MODEL=${R11_MODEL:?}
PROMPT=${R11_PROMPT:?}
CAP_S=${R11_CAP_S:-180}
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
unset PYTHONPATH MLX_SDPA_NO_WMMA FA_PROFILE R140_PROMPT_JSON R141_PROMPT_JSON MLX_ROCM_R159 MLX_ROCM_RETILE_ATTENTION MLX_ROCM_QMM_FUSED_UNPACK
ulimit -c 0
if [ -e "$ROOT" ] && [ -n "$(find "$ROOT" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
  printf 'R11-ABORT output_dir_nonempty dir=%s\n' "$ROOT"
  exit 2
fi
mkdir -p "$ROOT/raw" "$ROOT/logs" "$ROOT/results"
PYROOT=$VENV/lib/python3.14/site-packages
PY=$VENV/bin/python
for path in "$PY" "$PROBE" "$PYROOT/mlx/lib/libmlx.so" "$MODEL" "$PROMPT"; do
  [ -e "$path" ] || { printf 'R11-ABORT missing=%s\n' "$path"; exit 1; }
done
[ "$(md5sum "$PYROOT/mlx/lib/libmlx.so" | cut -d' ' -f1)" = "$MD5" ] || { printf 'R11-ABORT wheel_mismatch\n'; exit 1; }
[ "$(git -C "$REPO" rev-parse HEAD)" = "$HEAD" ] || { printf 'R11-ABORT repo_head_mismatch\n'; exit 1; }
[ -z "$(git -C "$REPO" status --porcelain)" ] || { printf 'R11-ABORT repo_not_clean\n'; exit 1; }
exec 9>>$HOME/gpu.lock.1
if ! flock -n 9; then printf 'R11-ABORT gpu_lock_held\n'; exit 4; fi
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
  log "R11-ADMISSION-SESSION-DONE iso=$done_iso elapsed_s=$((done_epoch-START_EPOCH)) rc=$rc failed=$FAILED env_diff=$ENV_DIFF"
}
trap finish EXIT
log "R11-ADMISSION-START iso=$START_ISO cap_s=$CAP_S wheel_md5=$MD5 head=$HEAD reps=10 fused_unpack=UNSET"
make_env() {
  flag=$1
  output=$2
  (
    cd "$REPO" || exit 1
    env -u MLX_ROCM_QMM_FUSED_UNPACK MLX_ROCM_RETILE_ATTENTION=0 MLX_ROCM_R159=1 MLX_ROCM_ATTENTION_KEY_TILE_128="$flag" PYTHONPATH="$PYROOT:$DEPS" R89_PYROOT="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE=R11_ADMISSION R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=1 MLX_ROCM_QMM_PATH_TRACE=1 R141_PROMPT_JSON="$PROMPT" bash -c 'env | sort'
  ) >"$output"
}
make_env 0 "$ROOT/logs/control.env"
make_env 1 "$ROOT/logs/candidate.env"
if grep -q '^MLX_ROCM_QMM_FUSED_UNPACK=' "$ROOT/logs/control.env" "$ROOT/logs/candidate.env"; then
  log 'R11-PRE-ARM-ENV-DIFF-FAIL reason=FUSED_UNPACK_PRESENT'
  exit 2
fi
grep -v '^MLX_ROCM_ATTENTION_KEY_TILE_128=' "$ROOT/logs/control.env" >"$ROOT/logs/control.normalized.env"
grep -v '^MLX_ROCM_ATTENTION_KEY_TILE_128=' "$ROOT/logs/candidate.env" >"$ROOT/logs/candidate.normalized.env"
if diff -u "$ROOT/logs/control.normalized.env" "$ROOT/logs/candidate.normalized.env" >"$ROOT/logs/env.diff"; then
  ENV_DIFF=PASS
  log 'R11-PRE-ARM-ENV-DIFF status=PASS allowed=MLX_ROCM_ATTENTION_KEY_TILE_128 control_flag=0 candidate_flag=1'
else
  ENV_DIFF=FAIL
  cat "$ROOT/logs/env.diff" >>"$ROOT/session.log"
  log 'R11-PRE-ARM-ENV-DIFF-FAIL reason=UNEXPECTED_ENV_DIFF'
  exit 2
fi
printf 'R11-ENV-FULL arm=control file=%s\n' "$ROOT/logs/control.env" >>"$ROOT/session.log"
cat "$ROOT/logs/control.env" >>"$ROOT/session.log"
printf 'R11-ENV-FULL arm=candidate file=%s\n' "$ROOT/logs/candidate.env" >>"$ROOT/session.log"
cat "$ROOT/logs/candidate.env" >>"$ROOT/session.log"
run_arm() {
  label=$1
  flag=$2
  out="$ROOT/raw/$label"
  logfile="$ROOT/logs/$label.log"
  if [ -d "$out" ] && [ -n "$(find "$out" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
    log "R11-ABORT arm_output_nonempty label=$label"
    FAILED=1
    return 2
  fi
  mkdir -p "$out"
  log "R11-ADMISSION-ARM-START label=$label flag=MLX_ROCM_ATTENTION_KEY_TILE_128 value=$flag fused_unpack=UNSET reps=10"
  (
    cd "$REPO" || exit 1
    env -u MLX_ROCM_QMM_FUSED_UNPACK MLX_ROCM_RETILE_ATTENTION=0 MLX_ROCM_R159=1 MLX_ROCM_ATTENTION_KEY_TILE_128="$flag" PYTHONPATH="$PYROOT:$DEPS" R89_PYROOT="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE=R11_ADMISSION R70_REQUIRE_RESIDENCY=1 R70_REPS=10 R70_OUTPUT_GATE=1 MLX_ROCM_QMM_PATH_TRACE=1 R141_PROMPT_JSON="$PROMPT" timeout 90 "$PY" "$PROBE" phi4-mini "$MODEL" "$out" unprofiled
  ) >"$logfile" 2>&1
  rc=$?
  printf '%s\n' "$rc" >"$ROOT/results/$label.rc"
  if [ -f "$out/phi4-mini-unprofiled.json" ]; then cp "$out/phi4-mini-unprofiled.json" "$ROOT/results/$label.json"; fi
  log "R11-ADMISSION-ARM-DONE label=$label rc=$rc"
  return "$rc"
}
json_value() {
  "$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(eval(sys.argv[2]))' "$1" "$2"
}
run_arm control 0 || { FAILED=1; exit 1; }
control_json="$ROOT/results/control.json"
if [ ! -f "$control_json" ]; then log 'R11-ADMISSION-FAIL reason=MISSING_CONTROL_JSON'; exit 1; fi
control_median=$(json_value "$control_json" 'd.get("steady",{}).get("median_ms")')
control_stream=$(json_value "$control_json" 'd.get("output_gate",{}).get("identity_1token",{}).get("stream_sha")')
control_logits=$(json_value "$control_json" 'd.get("output_gate",{}).get("identity_8token",{}).get("logits_sha256")')
log "R11-ADMISSION-CONTROL median_ms=$control_median stream=$control_stream logits=$control_logits"
if ! python3 - "$control_median" <<'PY'
import sys
value=float(sys.argv[1])
raise SystemExit(0 if 142.8754 <= value <= 148.7583 else 1)
PY
then
  log "R11-ADMISSION-WALL-LABEL reason=SESSION_REPEAT_REQUIRED median_ms=$control_median band=142.8754-148.7583"
fi
[ "$control_stream" = 3cb65cad26f0a517 ] || { log 'R11-ADMISSION-FAIL reason=CONTROL_STREAM'; exit 1; }
[ "$control_logits" = db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 ] || { log 'R11-ADMISSION-FAIL reason=CONTROL_LOGITS'; exit 1; }
log 'R11-ADMISSION-CONTROL-PASS'
run_arm candidate 1 || { FAILED=1; exit 1; }
python3 "$GATE" --arm-log "$ROOT/logs/candidate.log" --require-route attention-key128 --output "$ROOT/route-presence.json" >"$ROOT/logs/route-presence.stdout" || { log 'R11-ROUTE-PRESENCE-FAIL'; exit 1; }
log 'R11-ROUTE-PRESENCE-PASS'
candidate_json="$ROOT/results/candidate.json"
candidate_stream=$(json_value "$candidate_json" 'd.get("output_gate",{}).get("identity_1token",{}).get("stream_sha")')
candidate_logits=$(json_value "$candidate_json" 'd.get("output_gate",{}).get("identity_8token",{}).get("logits_sha256")')
log "R11-ADMISSION-CANDIDATE stream=$candidate_stream logits=$candidate_logits"
[ "$candidate_stream" = 3cb65cad26f0a517 ] && [ "$candidate_logits" = db90f0326f0b0c001bde9c943805ac8646ecc875015cd7b23486d16c145c2fc4 ] || { log 'R11-ADMISSION-FAIL reason=CANDIDATE_EXACTNESS'; exit 1; }
log 'R11-ADMISSION-PASS'
