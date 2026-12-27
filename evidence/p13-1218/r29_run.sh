#!/bin/bash
# ROUND 29: four full-depth prompt-length arms, default pin.
set -u
ATTEMPT=${ATTEMPT-1}
export ATTEMPT
BASE=${BASE-$HOME/tmp-r29}
OUT=${OUT-$BASE/r29a$ATTEMPT}
REPO=${REPO-$HOME/mlx-rocm}
PY=${PY-$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/bin/python}
PROBE=$REPO/evidence/p13-1218/r29_probe.py
ANALYZE=$REPO/evidence/p13-1218/r29_analyze.py
FINALIZE=$REPO/evidence/p13-1218/r29_finalize.py
SO=$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx/lib/libmlx.so
PROMPT=$REPO/harness/battery/identity_prompt.txt
MODEL_SRC=${R29_MODEL_SRC-}
PER_ARM_BOUND=60
SESSION_BOUND=240
DRY_BUDGET_BYTES=12000000000
EXPECTED_SO=7f741814096164ab1883328c11882965
TMPDIR=${R29_TMPDIR-$BASE/tmp}
export TMPDIR
if [ -z "${BOX_NAME:-}" ]; then echo "R29-ABORT BOX_NAME must come from the environment"; exit 1; fi
if [ -z "$MODEL_SRC" ] || [ ! -d "$MODEL_SRC" ]; then echo "R29-ABORT R29_MODEL_SRC must be a local model directory"; exit 1; fi
export BOX_NAME
if [ "${DRY:-0}" = "1" ]; then
    bytes=$(find -L "$MODEL_SRC" -name '*.safetensors' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {print s+0}')
    echo "R29-DRY py=$PY probe=$PROBE analyze=$ANALYZE finalize=$FINALIZE out=$OUT model=$MODEL_SRC tmpdir=$TMPDIR per_arm_bound=$PER_ARM_BOUND session_bound=$SESSION_BOUND"
    md5sum "$PROBE" 2>/dev/null | awk '{print "R29-DRY probe_md5", $1}'
    md5sum "$ANALYZE" 2>/dev/null | awk '{print "R29-DRY analyze_md5", $1}'
    md5sum "$FINALIZE" 2>/dev/null | awk '{print "R29-DRY finalize_md5", $1}'
    md5sum "$SO" 2>/dev/null | awk '{print "R29-DRY wheel_so_md5", $1}'
    dry_rc=0
    if [ "$bytes" -eq 0 ] || [ "$bytes" -gt "$DRY_BUDGET_BYTES" ]; then dry_rc=1; fi
    for t in 978 489 244 122; do
        echo "R29-DRY T=$t command=\"env -u MLX_ROCM_DEQUANT_F32_PIN TMPDIR=$TMPDIR timeout -k 5 $PER_ARM_BOUND $PY $PROBE $t $MODEL_SRC $OUT/raw\" weight_file_bytes=$bytes budget_bytes=$DRY_BUDGET_BYTES"
    done
    echo "R29-DRY-BUDGET arms=4 budget_bytes=$DRY_BUDGET_BYTES rc=$dry_rc"
    echo "R29-DRY-DONE $(date -u +%H:%M:%S) rc=$dry_rc"
    exit "$dry_rc"
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then echo "R29-ABORT $OUT exists and is non-empty"; exit 1; fi
mkdir -p "$OUT/raw" "$TMPDIR"
SESSION_RAW=$OUT/raw/session.log
echo "R29-START $(date -u +%H:%M:%S) attempt=$ATTEMPT arms=T978,T489,T244,T122 per_arm_bound=$PER_ARM_BOUND session_bound=$SESSION_BOUND" > "$SESSION_RAW"
{
    echo "R29-PROBE-MD5 $(md5sum "$PROBE" | awk '{print $1}')"
    echo "R29-ANALYZE-MD5 $(md5sum "$ANALYZE" | awk '{print $1}')"
    echo "R29-FINALIZE-MD5 $(md5sum "$FINALIZE" | awk '{print $1}')"
    echo "R29-WHEEL-SO-MD5 $(md5sum "$SO" | awk '{print $1}')"
    echo "R29-PROMPT-MD5 $(md5sum "$PROMPT" | awk '{print $1}')"
    echo "R29-CONFIG pin=default overrides=none tmpdir=$TMPDIR box_name_source=environment"
} >> "$SESSION_RAW"
if [ "$(md5sum "$SO" | awk '{print $1}')" != "$EXPECTED_SO" ]; then echo "R29-ABORT wheel md5 mismatch" >> "$SESSION_RAW"; exit 1; fi
cd "$REPO" || exit 1
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then echo "R29-ABORT gpu.lock.1 held by another job" >> "$SESSION_RAW"; exit 1; fi
LOCKED=1
cleanup() { if [ "${LOCKED:-0}" = "1" ]; then flock -u 9; LOCKED=0; fi; }
trap cleanup EXIT
start_epoch=$(date +%s)
run_arm() {
    t=$1
    now=$(date +%s)
    if [ $((now-start_epoch)) -ge $((SESSION_BOUND-20)) ]; then
        echo "R29-SESSION-STOP T=$t reason=session_bound" >> "$SESSION_RAW"
        return 124
    fi
    log="$OUT/raw/T$t.log"
    echo "R29-ARM-START $(date -u +%H:%M:%S) T=$t" >> "$SESSION_RAW"
    arm_start=$(date +%s)
    env -u MLX_ROCM_DEQUANT_F32_PIN TMPDIR="$TMPDIR" timeout -k 5 "$PER_ARM_BOUND" "$PY" "$PROBE" "$t" "$MODEL_SRC" "$OUT/raw" > "$log" 2>&1
    arm_rc=$?
    echo "R29-ARM-DONE $(date -u +%H:%M:%S) T=$t rc=$arm_rc elapsed_s=$(( $(date +%s)-arm_start ))" >> "$SESSION_RAW"
    grep -a '^B-R29' "$log" >> "$SESSION_RAW" || true
    return "$arm_rc"
}
run_rc=0
for t in 978 489 244 122; do
    if ! run_arm "$t"; then run_rc=1; fi
done
echo "R29-ARMS-DONE $(date -u +%H:%M:%S) rc=$run_rc" >> "$SESSION_RAW"
export R29_PROBE="$PROBE" R29_ANALYZE="$ANALYZE" R29_SO="$SO" R29_PROMPT="$PROMPT"
python3 "$ANALYZE" "$OUT/raw" > "$OUT/raw/analysis.log" 2>&1
analysis_rc=$?
echo "R29-ANALYZE rc=$analysis_rc" >> "$SESSION_RAW"
if [ "$analysis_rc" -ne 0 ]; then run_rc=1; fi
if [ ! -s "$OUT/raw/analysis.json" ]; then printf '{"status":"RUN_FAILED","run_rc":%d}\n' "$run_rc" > "$OUT/raw/analysis.json"; fi
if [ ! -s "$OUT/raw/terminal.md" ]; then printf '# ROUND 29 terminal\n\nRun failed rc=%d; see session.log and arm logs. No fit published.\n' "$run_rc" > "$OUT/raw/terminal.md"; fi
echo "R29-DONE $(date -u +%H:%M:%S) rc=$run_rc" >> "$SESSION_RAW"
python3 "$FINALIZE" "$OUT" "$HOME" "$BOX_NAME" "$PROBE" "$ANALYZE" "$SO" "$PROMPT" "$run_rc" > "$OUT/raw/finalize.log" 2>&1
finalize_rc=$?
echo "R29-FINALIZE rc=$finalize_rc" >> "$SESSION_RAW"
if [ "$finalize_rc" -ne 0 ]; then run_rc=1; fi
cleanup
trap - EXIT
exit "$run_rc"
