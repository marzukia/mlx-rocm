#!/bin/bash
# ROUND 28: phi4-mini pin default / pin0 / pin default, one process per arm.
set -u
ATTEMPT=${ATTEMPT-1}
export ATTEMPT
BASE=${BASE-/tmp/p138b}
OUT=${OUT-$BASE/r28a$ATTEMPT}
REPO=${REPO-$HOME/mlx-rocm}
PY=${PY-$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/bin/python}
PROBE=$REPO/evidence/p13-1218/r28_pin_probe.py
ANALYZE=$REPO/evidence/p13-1218/r28_analyze.py
FINALIZE=$REPO/evidence/p13-1218/r28_finalize.py
SO=$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx/lib/libmlx.so
MODEL_SRC=${R28_MODEL_SRC-}
PER_ARM_BOUND=60
SESSION_BOUND=240
DRY_BUDGET_BYTES=12000000000
if [ -z "${BOX_NAME:-}" ]; then echo "R28-ABORT BOX_NAME must come from the environment"; exit 1; fi
if [ -z "$MODEL_SRC" ] || [ ! -d "$MODEL_SRC" ]; then echo "R28-ABORT R28_MODEL_SRC must be a local model directory"; exit 1; fi
export BOX_NAME
if [ "${DRY:-0}" = "1" ]; then
    bytes=$(find -L "$MODEL_SRC" -name '*.safetensors' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {print s+0}')
    echo "R28-DRY py=$PY probe=$PROBE analyze=$ANALYZE finalize=$FINALIZE out=$OUT model=$MODEL_SRC per_arm_bound=$PER_ARM_BOUND session_bound=$SESSION_BOUND"
    md5sum "$PROBE" 2>/dev/null | awk '{print "R28-DRY probe_md5", $1}'
    md5sum "$ANALYZE" 2>/dev/null | awk '{print "R28-DRY analyze_md5", $1}'
    md5sum "$FINALIZE" 2>/dev/null | awk '{print "R28-DRY finalize_md5", $1}'
    md5sum "$SO" 2>/dev/null | awk '{print "R28-DRY wheel_so_md5", $1}'
    dry_rc=0
    if [ "$bytes" -eq 0 ] || [ "$bytes" -gt "$DRY_BUDGET_BYTES" ]; then dry_rc=1; fi
    for arm in A B C; do
        if [ "$arm" = B ]; then pin_cmd='env MLX_ROCM_DEQUANT_F32_PIN=0'; pin_env=0; else pin_cmd='env -u MLX_ROCM_DEQUANT_F32_PIN'; pin_env=default; fi
        echo "R28-DRY arm=$arm pin_env=$pin_env command=\"$pin_cmd timeout -k 5 $PER_ARM_BOUND $PY $PROBE $MODEL_SRC $arm $OUT/raw\" weight_file_bytes=$bytes budget_bytes=$DRY_BUDGET_BYTES"
    done
    echo "R28-DRY-BUDGET arms=3 budget_bytes=$DRY_BUDGET_BYTES rc=$dry_rc"
    echo "R28-DRY-DONE $(date -u +%H:%M:%S) rc=$dry_rc"
    exit "$dry_rc"
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then echo "R28-ABORT $OUT exists and is non-empty"; exit 1; fi
mkdir -p "$OUT/raw"
SESSION_RAW=$OUT/raw/session.log
echo "R28-START $(date -u +%H:%M:%S) attempt=$ATTEMPT arms=A,B,C per_arm_bound=$PER_ARM_BOUND session_bound=$SESSION_BOUND" > "$SESSION_RAW"
{
    echo "R28-PROBE-MD5 $(md5sum "$PROBE" | awk '{print $1}')"
    echo "R28-ANALYZE-MD5 $(md5sum "$ANALYZE" | awk '{print $1}')"
    echo "R28-FINALIZE-MD5 $(md5sum "$FINALIZE" | awk '{print $1}')"
    echo "R28-WHEEL-SO-MD5 $(md5sum "$SO" | awk '{print $1}')"
    echo "R28-CONFIG pin_arms=A:default,B:0,C:default box_name_source=environment"
} >> "$SESSION_RAW"
run_rc=0
cd "$REPO" || exit 1
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then echo "R28-ABORT gpu.lock.1 held by another job" >> "$SESSION_RAW"; exit 1; fi
LOCKED=1
cleanup() { if [ "${LOCKED:-0}" = "1" ]; then flock -u 9; LOCKED=0; fi; }
trap cleanup EXIT
start_epoch=$(date +%s)
run_arm() {
    arm=$1
    now=$(date +%s)
    if [ $((now-start_epoch)) -ge $((SESSION_BOUND-20)) ]; then
        echo "R28-SESSION-STOP arm=$arm reason=session_bound" >> "$SESSION_RAW"
        return 124
    fi
    log="$OUT/raw/arm_${arm}.log"
    echo "R28-ARM-START $(date -u +%H:%M:%S) arm=$arm" >> "$SESSION_RAW"
    arm_start=$(date +%s)
    if [ "$arm" = B ]; then
        env MLX_ROCM_DEQUANT_F32_PIN=0 timeout -k 5 "$PER_ARM_BOUND" "$PY" "$PROBE" "$MODEL_SRC" "$arm" "$OUT/raw" > "$log" 2>&1
    else
        env -u MLX_ROCM_DEQUANT_F32_PIN timeout -k 5 "$PER_ARM_BOUND" "$PY" "$PROBE" "$MODEL_SRC" "$arm" "$OUT/raw" > "$log" 2>&1
    fi
    arm_rc=$?
    echo "R28-ARM-DONE $(date -u +%H:%M:%S) arm=$arm rc=$arm_rc elapsed_s=$(( $(date +%s)-arm_start ))" >> "$SESSION_RAW"
    grep -a '^B-R28' "$log" >> "$SESSION_RAW" || true
    return "$arm_rc"
}
for arm in A B C; do
    if ! run_arm "$arm"; then run_rc=1; fi
done
echo "R28-ARMS-DONE $(date -u +%H:%M:%S) rc=$run_rc" >> "$SESSION_RAW"
export R28_PROBE="$PROBE" R28_ANALYZE="$ANALYZE" R28_SO="$SO"
python3 "$ANALYZE" "$OUT/raw" > "$OUT/raw/analysis.log" 2>&1
analysis_rc=$?
echo "R28-ANALYZE rc=$analysis_rc" >> "$SESSION_RAW"
if [ "$analysis_rc" -ne 0 ]; then run_rc=1; fi
if [ ! -s "$OUT/raw/analysis.json" ]; then printf '{"status":"RUN_FAILED","run_rc":%d}\n' "$run_rc" > "$OUT/raw/analysis.json"; fi
if [ ! -s "$OUT/raw/terminal.md" ]; then printf '# ROUND 28 terminal\n\nRun failed rc=%d; see session.log and arm logs. No read published.\n' "$run_rc" > "$OUT/raw/terminal.md"; fi
echo "R28-DONE $(date -u +%H:%M:%S) rc=$run_rc" >> "$SESSION_RAW"
python3 "$FINALIZE" "$OUT" "$HOME" "$BOX_NAME" "$PROBE" "$ANALYZE" "$SO" "$run_rc" > "$OUT/raw/finalize.log" 2>&1
finalize_rc=$?
echo "R28-FINALIZE rc=$finalize_rc" >> "$SESSION_RAW"
if [ "$finalize_rc" -ne 0 ]; then run_rc=1; fi
cleanup
trap - EXIT
exit "$run_rc"
