#!/bin/bash
set -u
ROOT=${R20_PROFILE_ROOT:?}
REPO=${R20_PROFILE_REPO:?}
VENV=${R20_PROFILE_VENV:?}
DEPS=${R20_PROFILE_DEPS:?}
PROBE=${R20_PROFILE_PROBE:?}
PROFILER=${R20_PROFILE_PROFILER:?}
AUDIT=${R20_PROFILE_AUDIT:?}
GATE=${R20_PROFILE_GATE:?}
COMPARE=${R20_PROFILE_COMPARE:?}
MD5=${R20_PROFILE_MD5:?}
HEAD=${R20_PROFILE_HEAD:?}
MODEL=${R20_PROFILE_MODEL:?}
PROMPT=${R20_PROFILE_PROMPT:?}
FUSED_UNPACK=UNSET
export R20_PROFILE_CANDIDATE_SPLIT=${R20_PROFILE_CANDIDATE_SPLIT:-2}
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
unset PYTHONPATH MLX_SDPA_NO_WMMA FA_PROFILE R140_PROMPT_JSON R141_PROMPT_JSON MLX_ROCM_R159 MLX_ROCM_RETILE_ATTENTION MLX_ROCM_QMM_FUSED_UNPACK MLX_ROCM_ATTENTION_SPLIT_KEY MLX_ROCM_ATTENTION_KEY_TILE_128 MLX_ROCM_ATTENTION_M128
ulimit -c 0
if [ -e "$ROOT" ] && [ -n "$(find "$ROOT" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
  printf 'R20-MECH-ABORT output_dir_nonempty dir=%s\n' "$ROOT"
  exit 2
fi
mkdir -p "$ROOT/logs" "$ROOT/results" "$ROOT/traces"
PYROOT=$VENV/lib/python3.14/site-packages
PY=$VENV/bin/python
[ "$(md5sum "$PYROOT/mlx/lib/libmlx.so" | cut -d' ' -f1)" = "$MD5" ] || { printf 'R20-MECH-ABORT wheel_mismatch\n'; exit 1; }
[ "$(git -C "$REPO" rev-parse HEAD)" = "$HEAD" ] || { printf 'R20-MECH-ABORT repo_head_mismatch\n'; exit 1; }
[ -z "$(git -C "$REPO" status --porcelain)" ] || { printf 'R20-MECH-ABORT repo_not_clean\n'; exit 1; }
exec 9>>$HOME/gpu.lock.1
if ! flock -n 9; then printf 'R20-MECH-ABORT gpu_lock_held\n'; exit 4; fi
printf '%s\n' 'r174-r3-mechanism' >&9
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
    printf 'elapsed_s=%s\nfailed=%s\nrc=%s\nwheel_md5=%s\nsource_head=%s\nenv_diff=%s\nbuild=false\ngpu_used=true\n' "$((done_epoch-START_EPOCH))" "$FAILED" "$rc" "$MD5" "$HEAD" "$ENV_DIFF"
  } >"$ROOT/session.env"
  log "R20-MECH-SESSION-DONE iso=$done_iso elapsed_s=$((done_epoch-START_EPOCH)) rc=$rc failed=$FAILED env_diff=$ENV_DIFF"
}
trap finish EXIT
log "R20-MECH-START iso=$START_ISO wheel_md5=$MD5 head=$HEAD profiler=$PROFILER fused_unpack=$FUSED_UNPACK"
make_env() {
  flag=$1
  output=$2
  (
    cd "$REPO" || exit 1
    env -u MLX_ROCM_QMM_FUSED_UNPACK MLX_ROCM_RETILE_ATTENTION=0 MLX_ROCM_R159=1 MLX_ROCM_ATTENTION_KEY_TILE_128=0 MLX_ROCM_ATTENTION_M128=0 MLX_ROCM_ATTENTION_SPLIT_KEY="$flag" PYTHONPATH="$PYROOT:$DEPS" R89_PYROOT="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE=R20_PROFILE R70_REQUIRE_RESIDENCY=1 R70_REPS=2 R70_OUTPUT_GATE=1 MLX_ROCM_QMM_PATH_TRACE=1 R141_PROMPT_JSON="$PROMPT" bash -c 'env | sort'
  ) >"$output"
}
make_env 1 "$ROOT/logs/control.env"
make_env "$R20_PROFILE_CANDIDATE_SPLIT" "$ROOT/logs/candidate.env"
grep -v '^MLX_ROCM_ATTENTION_SPLIT_KEY=' "$ROOT/logs/control.env" >"$ROOT/logs/control.normalized.env"
grep -v '^MLX_ROCM_ATTENTION_SPLIT_KEY=' "$ROOT/logs/candidate.env" >"$ROOT/logs/candidate.normalized.env"
if grep -q '^MLX_ROCM_QMM_FUSED_UNPACK=' "$ROOT/logs/control.env" "$ROOT/logs/candidate.env"; then
  log 'R20-PRE-ARM-ENV-DIFF-FAIL reason=FUSED_UNPACK_PRESENT'; exit 2
fi
if diff -u "$ROOT/logs/control.normalized.env" "$ROOT/logs/candidate.normalized.env" >"$ROOT/logs/env.diff"; then
  ENV_DIFF=PASS
  log "R20-PRE-ARM-ENV-DIFF status=PASS allowed=MLX_ROCM_ATTENTION_SPLIT_KEY control_flag=1 candidate_flag=$R20_PROFILE_CANDIDATE_SPLIT"
else
  ENV_DIFF=FAIL; cat "$ROOT/logs/env.diff" >>"$ROOT/session.log"; log 'R20-PRE-ARM-ENV-DIFF-FAIL reason=UNEXPECTED_ENV_DIFF'; exit 2
fi
run_arm() {
  label=$1
  flag=$2
  trace="$ROOT/traces/$label"
  mkdir -p "$trace"
  log "R20-MECH-ARM-START label=$label flag=MLX_ROCM_ATTENTION_SPLIT_KEY value=$flag fused_unpack=$FUSED_UNPACK reps=2"
  (
    cd "$REPO" || exit 1
    timeout -k 5 90 "$PROFILER" --pmc OccupancyPercent MeanOccupancyPerCU --kernel-trace -d "$trace" -f csv -- env -u MLX_ROCM_QMM_FUSED_UNPACK MLX_ROCM_RETILE_ATTENTION=0 MLX_ROCM_R159=1 MLX_ROCM_ATTENTION_KEY_TILE_128=0 MLX_ROCM_ATTENTION_M128=0 MLX_ROCM_ATTENTION_SPLIT_KEY="$flag" PYTHONPATH="$PYROOT:$DEPS" R89_PYROOT="$PYROOT" R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$MD5" R70_BINARY_SOURCE=R20_PROFILE R70_REQUIRE_RESIDENCY=1 R70_REPS=2 R70_OUTPUT_GATE=1 MLX_ROCM_QMM_PATH_TRACE=1 R141_PROMPT_JSON="$PROMPT" "$PY" "$PROBE" phi4-mini "$MODEL" "$ROOT/raw-$label" unprofiled
  ) >"$ROOT/logs/$label.log" 2>&1
  rc=$?
  if [ -d "$REPO/.rocprofv3" ]; then mv "$REPO/.rocprofv3" "$ROOT/profiler-cache-$label"; fi
  printf '%s\n' "$rc" >"$ROOT/results/$label.rc"
  rows=$("$PY" -c 'import sys; from pathlib import Path; root=Path(sys.argv[1]); print(sum(max(0,sum(1 for _ in f.open(errors="replace"))-1) for f in root.rglob("*_kernel_trace.csv")))' "$trace")
  log "R20-PROFILE-ROW-COUNT label=$label rows=$rows rc=$rc"
  if [ "$rc" -ne 0 ] || [ "$rows" -eq 0 ]; then
    log "R20-PROFILE-ABORT label=$label reason=ZERO_TRACE_ROWS_OR_PROFILER_RC"
    FAILED=1
    return 1
  fi
  python3 "$AUDIT" --raw "$ROOT/raw-$label/phi4-mini-unprofiled.json" --trace "$trace" --output "$ROOT/analysis-$label.json" >"$ROOT/logs/$label.rollup.log" || return 1
  cat "$ROOT/logs/$label.rollup.log" >>"$ROOT/logs/$label.log"
  log "R20-PROFILE-OK label=$label rows=$rows"
  return 0
}
run_arm control 1 || exit 1
run_arm candidate "$R20_PROFILE_CANDIDATE_SPLIT" || exit 1
python3 "$GATE" --arm-log "$ROOT/logs/candidate.log" --require-route attention-split-key --output "$ROOT/route-presence.json" >"$ROOT/logs/route-presence.stdout" || exit 1
# The profiled pair is the class-leg instrument only. Admission exactness is
# enforced by the unprofiled wall arms, whose identity pins are checked per run.
python3 "$COMPARE" --control "$ROOT/analysis-control.json" --candidate "$ROOT/analysis-candidate.json" --control-log "$ROOT/logs/control.log" --candidate-log "$ROOT/logs/candidate.log" --output "$ROOT/mechanism-analysis.json"
log 'R20-MECH-PROFILE-PASS'
