#!/bin/bash
# ROUND 27: real-weight dense REF and affine-q4 arms for the four frozen classes.
set -u
ATTEMPT=${ATTEMPT-1}
export ATTEMPT
BASE=${BASE-/tmp/p137b}
OUT=${OUT-$BASE/r27a$ATTEMPT}
REPO=${REPO-$HOME/mlx-rocm}
PY=${PY-$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/bin/python}
EXTRACT=$REPO/evidence/p13-1218/r26_extract.py
REPLAY=$REPO/evidence/p13-1218/r27_quantized_replay.py
ANALYZE=$REPO/evidence/p13-1218/r27_analyze.py
FINALIZE=$REPO/evidence/p13-1218/r27_finalize.py
SO=$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx/lib/libmlx.so
SHAPE_SOURCE=$REPO/evidence/p13-1218/r25a1/L32.log
MODEL_SRC=${R27_MODEL_SRC-}
PER_ARM_BOUND=60
SESSION_BOUND=240
DRY_BUDGET_BYTES=12000000000
if [ -z "${BOX_NAME:-}" ]; then echo "R27-ABORT BOX_NAME must come from the environment"; exit 1; fi
if [ -z "$MODEL_SRC" ] || [ ! -d "$MODEL_SRC" ]; then echo "R27-ABORT R27_MODEL_SRC must be a local model directory"; exit 1; fi
export BOX_NAME
if [ "${DRY:-0}" = "1" ]; then
    DRY_TMP=$(mktemp -d)
    trap 'rm -rf "$DRY_TMP"' EXIT
    python3 "$EXTRACT" "$SHAPE_SOURCE" "$DRY_TMP/shape.json" >/dev/null 2>&1
    extract_rc=$?
    bytes=$(find -L "$MODEL_SRC" -name '*.safetensors' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {print s+0}')
    echo "R27-DRY py=$PY extract=$EXTRACT replay=$REPLAY analyze=$ANALYZE finalize=$FINALIZE out=$OUT model=$MODEL_SRC per_arm_bound=$PER_ARM_BOUND session_bound=$SESSION_BOUND"
    md5sum "$EXTRACT" 2>/dev/null | awk '{print "R27-DRY extract_md5", $1}'
    md5sum "$REPLAY" 2>/dev/null | awk '{print "R27-DRY replay_md5", $1}'
    md5sum "$ANALYZE" 2>/dev/null | awk '{print "R27-DRY analyze_md5", $1}'
    md5sum "$FINALIZE" 2>/dev/null | awk '{print "R27-DRY finalize_md5", $1}'
    md5sum "$SO" 2>/dev/null | awk '{print "R27-DRY wheel_so_md5", $1}'
    if [ "$extract_rc" -eq 0 ]; then
        python3 - "$DRY_TMP/shape.json" "$PY" "$REPLAY" "$OUT/raw" "$DRY_BUDGET_BYTES" "$MODEL_SRC" "$bytes" <<'PY'
import json,sys
from pathlib import Path
shape=json.loads(Path(sys.argv[1]).read_text()); py,replay,out,budget,model,weight_bytes=sys.argv[2:]; budget=int(budget); weight_bytes=int(weight_bytes)
ordered=sorted(enumerate(shape['classes']),key=lambda item:item[1]['M']*item[1]['N']*item[1]['K'])
dry_rc=0 if weight_bytes<=budget and weight_bytes>0 else 1
for pos,(index,row) in enumerate(ordered):
    sizes=[]
    for key in ('replay_A_shape','replay_B_shape','replay_output_shape'):
        n=1
        for d in row[key]: n*=d
        sizes.append(n*2)
    total=sum(sizes)
    for arm,pin in (('quantized_q4','0'),('quantized_q4_default','default')):
        if arm=='quantized_q4_default' and pos!=3: continue
        if pin=='default':
            command='env -u MLX_ROCM_DEQUANT_F32_PIN R27_MODEL_SRC=%s timeout -k 5 60 %s %s %s %d %s %s'%(model,py,replay,out+'/shape_list.json',pos,arm,out)
        else:
            command='R27_MODEL_SRC=%s MLX_ROCM_DEQUANT_F32_PIN=0 timeout -k 5 60 %s %s %s %d %s %s'%(model,py,replay,out+'/shape_list.json',pos,arm,out)
        print('R27-DRY class_index=%d position=%d arm=%s command="%s" allocation_bytes=%d weight_file_bytes=%d budget_bytes=%d'%(index,pos,arm,command,total,weight_bytes,budget))
        if total>budget: dry_rc=1
print('R27-DRY-BUDGET classes=4 arms=5 budget_bytes=%d rc=%d'%(budget,dry_rc))
raise SystemExit(dry_rc)
PY
        dry_rc=$?
    else
        dry_rc=$extract_rc
    fi
    echo "R27-DRY-DONE $(date -u +%H:%M:%S) rc=$dry_rc"
    exit "$dry_rc"
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then echo "R27-ABORT $OUT exists and is non-empty"; exit 1; fi
mkdir -p "$OUT/raw"
SESSION_RAW=$OUT/raw/session.log
echo "R27-START $(date -u +%H:%M:%S) attempt=$ATTEMPT classes=4 arms=quantized_q4,quantized_q4_default per_arm_bound=$PER_ARM_BOUND session_bound=$SESSION_BOUND" > "$SESSION_RAW"
{
    echo "R27-EXTRACT-MD5 $(md5sum "$EXTRACT" | awk '{print $1}')"
    echo "R27-REPLAY-MD5 $(md5sum "$REPLAY" | awk '{print $1}')"
    echo "R27-ANALYZE-MD5 $(md5sum "$ANALYZE" | awk '{print $1}')"
    echo "R27-FINALIZE-MD5 $(md5sum "$FINALIZE" | awk '{print $1}')"
    echo "R27-WHEEL-SO-MD5 $(md5sum "$SO" | awk '{print $1}')"
    echo "R27-CONFIG pin=0 plus largest-class default box_name_source=environment"
} >> "$SESSION_RAW"
run_rc=0
python3 "$EXTRACT" "$SHAPE_SOURCE" "$OUT/raw/shape_list.json" > "$OUT/raw/extract.log" 2>&1
extract_rc=$?
echo "R27-EXTRACT rc=$extract_rc" >> "$SESSION_RAW"
if [ "$extract_rc" -ne 0 ]; then run_rc=1; fi
LOCKED=0
cleanup() { if [ "${LOCKED:-0}" = "1" ]; then flock -u 9; LOCKED=0; fi; }
trap cleanup EXIT
if [ "$run_rc" -eq 0 ]; then
    cd "$REPO" || exit 1
    exec 9>"$HOME/gpu.lock.1"
    if ! flock -n 9; then echo "R27-ABORT gpu.lock.1 held by another job" >> "$SESSION_RAW"; exit 1; fi
    LOCKED=1
fi
start_epoch=$(date +%s)
run_arm() {
    pos=$1; arm=$2; pin=${3-0}
    now=$(date +%s)
    if [ $((now-start_epoch)) -ge $((SESSION_BOUND-20)) ]; then
        echo "R27-SESSION-STOP position=$pos arm=$arm reason=session_bound" >> "$SESSION_RAW"
        return 124
    fi
    log="$OUT/raw/${arm}_${pos}.log"
    echo "R27-ARM-START $(date -u +%H:%M:%S) position=$pos arm=$arm" >> "$SESSION_RAW"
    arm_start=$(date +%s)
    if [ "$pin" = "default" ]; then
        env -u MLX_ROCM_DEQUANT_F32_PIN R27_MODEL_SRC="$MODEL_SRC" timeout -k 5 "$PER_ARM_BOUND" "$PY" "$REPLAY" "$OUT/raw/shape_list.json" "$pos" "$arm" "$OUT/raw" > "$log" 2>&1
    else
        env MLX_ROCM_DEQUANT_F32_PIN=0 R27_MODEL_SRC="$MODEL_SRC" timeout -k 5 "$PER_ARM_BOUND" "$PY" "$REPLAY" "$OUT/raw/shape_list.json" "$pos" "$arm" "$OUT/raw" > "$log" 2>&1
    fi
    arm_rc=$?
    echo "R27-ARM-DONE $(date -u +%H:%M:%S) position=$pos arm=$arm rc=$arm_rc elapsed_s=$(( $(date +%s)-arm_start ))" >> "$SESSION_RAW"
    grep -a '^B-R27' "$log" >> "$SESSION_RAW" || true
    return "$arm_rc"
}
if [ "$run_rc" -eq 0 ]; then
    for pos in 0 1 2 3; do
        if ! run_arm "$pos" quantized_q4; then run_rc=1; fi
    done
    if ! run_arm 3 quantized_q4_default default; then run_rc=1; fi
fi
echo "R27-ARMS-DONE $(date -u +%H:%M:%S) rc=$run_rc" >> "$SESSION_RAW"
if [ -s "$OUT/raw/shape_list.json" ]; then
    export R27_EXTRACT="$EXTRACT" R27_REPLAY="$REPLAY" R27_ANALYZE="$ANALYZE" R27_SO="$SO" R27_DENSE_BANK="$REPO/evidence/p13-1218/r26a3"
    python3 "$ANALYZE" "$OUT/raw" > "$OUT/raw/analysis.log" 2>&1
    analysis_rc=$?
    echo "R27-ANALYZE rc=$analysis_rc" >> "$SESSION_RAW"
    if [ "$analysis_rc" -ne 0 ]; then run_rc=1; fi
fi
if [ ! -s "$OUT/raw/analysis.json" ]; then printf '{"status":"RUN_FAILED","run_rc":%d}\n' "$run_rc" > "$OUT/raw/analysis.json"; fi
if [ ! -s "$OUT/raw/terminal.md" ]; then printf '# ROUND 27 terminal\n\nRun failed rc=%d; see session.log and arm logs. No read published.\n' "$run_rc" > "$OUT/raw/terminal.md"; fi
echo "R27-DONE $(date -u +%H:%M:%S) rc=$run_rc" >> "$SESSION_RAW"
python3 "$FINALIZE" "$OUT" "$HOME" "$BOX_NAME" "$REPLAY" "$ANALYZE" "$SO" "$run_rc" > "$OUT/raw/finalize.log" 2>&1
finalize_rc=$?
echo "R27-FINALIZE rc=$finalize_rc" >> "$SESSION_RAW"
if [ "$finalize_rc" -ne 0 ]; then run_rc=1; fi
cleanup
trap - EXIT
exit "$run_rc"
