#!/usr/bin/env bash
set -u
OUT=<HOME>/r40i-top10-20261222
PY=<HOME>/.venvs/mlx-rocm-p13/bin/python
PYROOT=<HOME>/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
MODEL=<HOME>/models/Phi-4-mini-instruct-q8full
PROMPT=<HOME>/r141-phi4-attempt3/phi4-prompt.json
mkdir -p "$OUT"
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
START_EPOCH=$(date +%s)
FAILED=0
finish() {
  RC=$?
  DONE_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  DONE_EPOCH=$(date +%s)
  printf 'start_iso=%s\ndone_iso=%s\nelapsed_s=%s\nfailed=%s\nrc=%s\ndecode=FROZEN\n' "$START_ISO" "$DONE_ISO" "$((DONE_EPOCH-START_EPOCH))" "$FAILED" "$RC" > "$OUT/session.env"
  echo "R40I-TOP10-SESSION-DONE iso=$DONE_ISO elapsed_s=$((DONE_EPOCH-START_EPOCH)) rc=$RC failed=$FAILED"
}
trap finish EXIT
run_cell() {
  LABEL=$1
  REPO=$2
  TARGET=$3
  ROUTE=$4
  if test "$ROUTE" = flag; then
    export MLX_ROCM_R159=1
  else
    unset MLX_ROCM_R159
  fi
  unset MLX_ROCM_QMM_PATH_TRACE MLX_ROCM_LAST_POS_LOGITS
  export PYTHONPATH="$TARGET:$PYROOT"
  export R89_PYROOT="$PYROOT"
  export R70_REPO="$REPO"
  export R140_PROMPT_JSON="$PROMPT"
  export R141_PROMPT_JSON="$PROMPT"
  export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
  echo "R40I-TOP10-ARM-START label=$LABEL route=$ROUTE"
  timeout 120 "$PY" <HOME>/r40i_top10.py "$LABEL" "$REPO" "$TARGET" "$MODEL" "$PROMPT" "$OUT"
  RC=$?
  if test "$RC" -ne 0; then FAILED=1; fi
  echo "R40I-TOP10-ARM-DONE label=$LABEL rc=$RC"
}
run_cell restored-flag <HOME>/r72-packed-read-v2-pr <HOME>/r112-final-target-20261222 flag
run_cell restored-noflag <HOME>/r72-packed-read-v2-pr <HOME>/r112-final-target-20261222 off
run_cell pr-flag <HOME>/r72-pr-control-20261222 <HOME>/r72-pr-target-20261221 flag
exit "$FAILED"
