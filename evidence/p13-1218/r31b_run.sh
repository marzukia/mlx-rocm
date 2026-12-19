#!/bin/bash
# ROUND 31b: one warm process, nine prompt arms, three rotated rounds.
set -u
ATTEMPT=${ATTEMPT-1}
export ATTEMPT
BASE=${BASE-$HOME/tmp-r29}
OUT=${OUT-$BASE/r31ba$ATTEMPT}
REPO=${REPO-$HOME/mlx-rocm}
PY=${PY-$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/bin/python}
PROBE=$REPO/evidence/p13-1218/r31b_probe.py
ANALYZE=$REPO/evidence/p13-1218/r31b_analyze.py
FINALIZE=$REPO/evidence/p13-1218/r29_finalize.py
FIT_LIB=$REPO/evidence/p13-1218/r29a2_analyze.py
REFERENCE=$REPO/evidence/p13-1218/r29a2a1/probe.json
SO=$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx/lib/libmlx.so
PROMPT=$REPO/harness/battery/identity_prompt.txt
MODEL_SRC=${R31B_MODEL_SRC-}
PER_ARM_BOUND=60
SESSION_BOUND=180
DRY_BUDGET_BYTES=12000000000
EXPECTED_SO=7f741814096164ab1883328c11882965
TMPDIR=${R29_TMPDIR-$BASE/tmp}
export TMPDIR
if [ -z "${BOX_NAME:-}" ]; then echo "R31B-ABORT BOX_NAME must come from the environment"; exit 1; fi
if [ -z "$MODEL_SRC" ] || [ ! -d "$MODEL_SRC" ]; then echo "R31B-ABORT R31B_MODEL_SRC must be a local model directory"; exit 1; fi
export BOX_NAME
if [ "${DRY:-0}" = "1" ]; then
    bytes=$(find -L "$MODEL_SRC" -name '*.safetensors' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {print s+0}')
    echo "R31B-DRY py=$PY probe=$PROBE analyze=$ANALYZE finalize=$FINALIZE fit_lib=$FIT_LIB reference=$REFERENCE out=$OUT model=$MODEL_SRC tmpdir=$TMPDIR per_arm_bound=$PER_ARM_BOUND session_bound=$SESSION_BOUND"
    md5sum "$PROBE" 2>/dev/null | awk '{print "R31B-DRY probe_md5", $1}'
    md5sum "$ANALYZE" 2>/dev/null | awk '{print "R31B-DRY analyze_md5", $1}'
    md5sum "$FINALIZE" 2>/dev/null | awk '{print "R31B-DRY finalize_md5", $1}'
    md5sum "$SO" 2>/dev/null | awk '{print "R31B-DRY wheel_so_md5", $1}'
    echo "R31B-DRY command=\"env -u MLX_ROCM_DEQUANT_F32_PIN TMPDIR=$TMPDIR timeout -k 5 $SESSION_BOUND $PY $PROBE $MODEL_SRC $OUT/raw\" weight_file_bytes=$bytes requested_allocation_bytes=$bytes budget_bytes=$DRY_BUDGET_BYTES"
    echo "R31B-DRY arms=380,400,420,440,460,470,480 reps_per_arm_per_round=2 rounds=3 rotation_shift=3 warmup=T978x3-discarded"
    if [ "$bytes" -eq 0 ] || [ "$bytes" -gt "$DRY_BUDGET_BYTES" ]; then echo "R31B-DRY-BUDGET rc=1"; exit 1; fi
    echo "R31B-DRY-BUDGET rc=0"
    echo "R31B-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then echo "R31B-ABORT $OUT exists and is non-empty"; exit 1; fi
mkdir -p "$OUT/raw" "$TMPDIR"
SESSION_RAW=$OUT/raw/session.log
echo "R31B-START $(date -u +%H:%M:%S) attempt=$ATTEMPT arms=7 reps_per_arm_per_round=2 rounds=3 per_arm_bound=$PER_ARM_BOUND session_bound=$SESSION_BOUND" > "$SESSION_RAW"
{
    echo "R31B-PROBE-MD5 $(md5sum "$PROBE" | awk '{print $1}')"
    echo "R31B-ANALYZE-MD5 $(md5sum "$ANALYZE" | awk '{print $1}')"
    echo "R31B-FINALIZE-MD5 $(md5sum "$FINALIZE" | awk '{print $1}')"
    echo "R31B-FIT-LIB-MD5 $(md5sum "$FIT_LIB" | awk '{print $1}')"
    echo "R31B-WHEEL-SO-MD5 $(md5sum "$SO" | awk '{print $1}')"
    echo "R31B-PROMPT-MD5 $(md5sum "$PROMPT" | awk '{print $1}')"
    echo "R31B-REFERENCE-MD5 $(md5sum "$REFERENCE" | awk '{print $1}')"
    echo "R31B-CONFIG pin=default overrides=none tmpdir=$TMPDIR box_name_source=environment"
} >> "$SESSION_RAW"
if [ "$(md5sum "$SO" | awk '{print $1}')" != "$EXPECTED_SO" ]; then echo "R31B-ABORT wheel md5 mismatch" >> "$SESSION_RAW"; exit 1; fi
cd "$REPO" || exit 1
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then echo "R31B-ABORT gpu.lock.1 held by another job" >> "$SESSION_RAW"; exit 1; fi
LOCKED=1
cleanup() { if [ "${LOCKED:-0}" = "1" ]; then flock -u 9; LOCKED=0; fi; }
trap cleanup EXIT
env -u MLX_ROCM_DEQUANT_F32_PIN TMPDIR="$TMPDIR" timeout -k 5 "$SESSION_BOUND" "$PY" "$PROBE" "$MODEL_SRC" "$OUT/raw" > "$OUT/raw/probe.log" 2>&1
probe_rc=$?
echo "R31B-ARMS-DONE $(date -u +%H:%M:%S) rc=$probe_rc" >> "$SESSION_RAW"
grep -a '^B-R31B' "$OUT/raw/probe.log" >> "$SESSION_RAW" || true
run_rc=$probe_rc
export R31B_PROBE="$PROBE" R31B_ANALYZE="$ANALYZE" R31B_FIT_LIB="$FIT_LIB" R31B_SO="$SO" R31B_PROMPT="$PROMPT" R31B_REFERENCE="$REFERENCE"
export R31B_ANCHORS="$REPO/evidence/p13-1218/r30ba1/analysis.json"
python3 "$ANALYZE" "$OUT/raw" > "$OUT/raw/analysis.log" 2>&1
analysis_rc=$?
echo "R31B-ANALYZE rc=$analysis_rc" >> "$SESSION_RAW"
if [ "$analysis_rc" -ne 0 ]; then run_rc=1; fi
if [ ! -s "$OUT/raw/analysis.json" ]; then printf '{"status":"RUN_FAILED","run_rc":%d}\n' "$run_rc" > "$OUT/raw/analysis.json"; fi
if [ ! -s "$OUT/raw/terminal.md" ]; then printf '# ROUND 31b terminal\n\nRun failed rc=%d; see session.log and probe.log. No fit published.\n' "$run_rc" > "$OUT/raw/terminal.md"; fi
echo "R31B-DONE $(date -u +%H:%M:%S) rc=$run_rc" >> "$SESSION_RAW"
python3 "$FINALIZE" "$OUT" "$HOME" "$BOX_NAME" "$PROBE" "$ANALYZE" "$SO" "$PROMPT" "$run_rc" > "$OUT/raw/finalize.log" 2>&1
finalize_rc=$?
echo "R31B-FINALIZE rc=$finalize_rc" >> "$SESSION_RAW"
if [ "$finalize_rc" -ne 0 ]; then run_rc=1; fi
cleanup
trap - EXIT
exit "$run_rc"
