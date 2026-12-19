#!/bin/bash
# ROUND 32: one warm process, three prompt arms, three rotated rounds.
set -u
ATTEMPT=${ATTEMPT-1}
export ATTEMPT
BASE=${BASE-$HOME/tmp-r29}
OUT=${OUT-$BASE/r32a$ATTEMPT}
REPO=${REPO-$HOME/mlx-rocm}
PY=${PY-$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/bin/python}
PROBE=$REPO/evidence/p13-1218/r32_probe.py
ANALYZE=$REPO/evidence/p13-1218/r32_analyze.py
FINALIZE=$REPO/evidence/p13-1218/r32_finalize.py
FIT_LIB=$REPO/evidence/p13-1218/r29a2_analyze.py
REFERENCE=$REPO/evidence/p13-1218/r29a2a1/probe.json
SO=$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx/lib/libmlx.so
PROMPT=$REPO/harness/battery/identity_prompt.txt
MODEL_SRC=${R32_MODEL_SRC-}
PER_ARM_BOUND=60
SESSION_BOUND=180
DRY_BUDGET_BYTES=12000000000
EXPECTED_SO=7f741814096164ab1883328c11882965
TMPDIR=${R29_TMPDIR-$BASE/tmp}
export TMPDIR
if [ -z "${BOX_NAME:-}" ]; then echo "R32-ABORT BOX_NAME must come from the environment"; exit 1; fi
if [ -z "$MODEL_SRC" ] || [ ! -d "$MODEL_SRC" ]; then echo "R32-ABORT R32_MODEL_SRC must be a local model directory"; exit 1; fi
export BOX_NAME
if [ "${DRY:-0}" = "1" ]; then
    bytes=$(find -L "$MODEL_SRC" -name '*.safetensors' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {print s+0}')
    echo "R32-DRY py=$PY probe=$PROBE analyze=$ANALYZE finalize=$FINALIZE fit_lib=$FIT_LIB reference=$REFERENCE out=$OUT model=$MODEL_SRC tmpdir=$TMPDIR per_arm_bound=$PER_ARM_BOUND session_bound=$SESSION_BOUND"
    md5sum "$PROBE" 2>/dev/null | awk '{print "R32-DRY probe_md5", $1}'
    md5sum "$ANALYZE" 2>/dev/null | awk '{print "R32-DRY analyze_md5", $1}'
    md5sum "$FINALIZE" 2>/dev/null | awk '{print "R32-DRY finalize_md5", $1}'
    md5sum "$SO" 2>/dev/null | awk '{print "R32-DRY wheel_so_md5", $1}'
    echo "R32-DRY command=\"env -u MLX_ROCM_DEQUANT_F32_PIN TMPDIR=$TMPDIR timeout -k 5 $SESSION_BOUND $PY $PROBE $MODEL_SRC $OUT/raw\" weight_file_bytes=$bytes requested_allocation_bytes=$bytes budget_bytes=$DRY_BUDGET_BYTES"
    echo "R32-DRY arms=420,500,978 reps_per_arm_per_round=2 rounds=3 rotation_shift=1 warmup=T978x3-discarded"
    if [ "$bytes" -eq 0 ] || [ "$bytes" -gt "$DRY_BUDGET_BYTES" ]; then echo "R32-DRY-BUDGET rc=1"; exit 1; fi
    echo "R32-DRY-BUDGET rc=0"
    echo "R32-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then echo "R32-ABORT $OUT exists and is non-empty"; exit 1; fi
mkdir -p "$OUT/raw" "$TMPDIR"
SESSION_RAW=$OUT/raw/session.log
echo "R32-START $(date -u +%H:%M:%S) attempt=$ATTEMPT arms=3 reps_per_arm_per_round=2 rounds=3 per_arm_bound=$PER_ARM_BOUND session_bound=$SESSION_BOUND" > "$SESSION_RAW"
{
    echo "R32-PROBE-MD5 $(md5sum "$PROBE" | awk '{print $1}')"
    echo "R32-ANALYZE-MD5 $(md5sum "$ANALYZE" | awk '{print $1}')"
    echo "R32-FINALIZE-MD5 $(md5sum "$FINALIZE" | awk '{print $1}')"
    echo "R32-FIT-LIB-MD5 $(md5sum "$FIT_LIB" | awk '{print $1}')"
    echo "R32-WHEEL-SO-MD5 $(md5sum "$SO" | awk '{print $1}')"
    echo "R32-PROMPT-MD5 $(md5sum "$PROMPT" | awk '{print $1}')"
    echo "R32-REFERENCE-MD5 $(md5sum "$REFERENCE" | awk '{print $1}')"
    echo "R32-CONFIG pin=default overrides=none tmpdir=$TMPDIR box_name_source=environment"
} >> "$SESSION_RAW"
if [ "$(md5sum "$SO" | awk '{print $1}')" != "$EXPECTED_SO" ]; then echo "R32-ABORT wheel md5 mismatch" >> "$SESSION_RAW"; exit 1; fi
cd "$REPO" || exit 1
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then echo "R32-ABORT gpu.lock.1 held by another job" >> "$SESSION_RAW"; exit 1; fi
LOCKED=1
cleanup() { if [ "${LOCKED:-0}" = "1" ]; then flock -u 9; LOCKED=0; fi; }
trap cleanup EXIT
env -u MLX_ROCM_DEQUANT_F32_PIN TMPDIR="$TMPDIR" timeout -k 5 "$SESSION_BOUND" "$PY" "$PROBE" "$MODEL_SRC" "$OUT/raw" > "$OUT/raw/probe.log" 2>&1
probe_rc=$?
echo "R32-ARMS-DONE $(date -u +%H:%M:%S) rc=$probe_rc" >> "$SESSION_RAW"
grep -a '^B-R32' "$OUT/raw/probe.log" >> "$SESSION_RAW" || true
run_rc=$probe_rc
export R32_PROBE="$PROBE" R32_ANALYZE="$ANALYZE" R32_FIT_LIB="$FIT_LIB" R32_SO="$SO" R32_PROMPT="$PROMPT" R32_REFERENCE="$REFERENCE"
export R32_ANCHORS="$REPO/evidence/p13-1218/r30ba1/analysis.json"
python3 "$ANALYZE" "$OUT/raw" > "$OUT/raw/analysis.log" 2>&1
analysis_rc=$?
echo "R32-ANALYZE rc=$analysis_rc" >> "$SESSION_RAW"
if [ "$analysis_rc" -ne 0 ]; then run_rc=1; fi
if [ ! -s "$OUT/raw/analysis.json" ]; then printf '{"status":"RUN_FAILED","run_rc":%d}\n' "$run_rc" > "$OUT/raw/analysis.json"; fi
if [ ! -s "$OUT/raw/terminal.md" ]; then printf '# ROUND 32 terminal\n\nRun failed rc=%d; see session.log and probe.log. No fit published.\n' "$run_rc" > "$OUT/raw/terminal.md"; fi
echo "R32-DONE $(date -u +%H:%M:%S) rc=$run_rc" >> "$SESSION_RAW"
python3 "$FINALIZE" "$OUT" "$HOME" "$BOX_NAME" "$PROBE" "$ANALYZE" "$SO" "$PROMPT" "$run_rc" > "$OUT/raw/finalize.log" 2>&1
finalize_rc=$?
echo "R32-FINALIZE rc=$finalize_rc" >> "$SESSION_RAW"
if [ "$finalize_rc" -ne 0 ]; then run_rc=1; fi
cleanup
trap - EXIT
exit "$run_rc"
