#!/bin/bash
# ROUND 26 corrected: CPU root read, per-class smoke, then per-class timed replay.
set -u
ATTEMPT=${ATTEMPT-2}
export ATTEMPT
BASE=${BASE-/tmp/p132b}
OUT=${OUT-$BASE/r26a$ATTEMPT}
REPO=${REPO-$HOME/mlx-rocm}
PY=${PY-$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/bin/python}
EXTRACT=$REPO/evidence/p13-1218/r26_extract.py
REPLAY=$REPO/evidence/p13-1218/r26_class_replay.py
ANALYZE=$REPO/evidence/p13-1218/r26_analyze.py
FINALIZE=$REPO/evidence/p13-1218/r26_finalize.py
SO=$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx/lib/libmlx.so
SHAPE_SOURCE=$REPO/evidence/p13-1218/r25a1/L32.log
ROOT_READ=$REPO/evidence/p13-1218/r26_root_read.md
PER_CLASS_BOUND=${PER_CLASS_BOUND-60}
SESSION_BOUND=${SESSION_BOUND-240}
DRY_BUDGET_BYTES=${DRY_BUDGET_BYTES-1000000000}
if [ -z "${BOX_NAME:-}" ]; then
    echo "R26-ABORT BOX_NAME must come from the environment"
    exit 1
fi
export BOX_NAME
if [ "${DRY:-0}" = "1" ]; then
    DRY_TMP=$(mktemp -d)
    trap 'rm -rf "$DRY_TMP"' EXIT
    python3 "$EXTRACT" "$SHAPE_SOURCE" "$DRY_TMP/shape.json" >/dev/null 2>&1
    extract_rc=$?
    echo "R26-DRY py=$PY extract=$EXTRACT replay=$REPLAY analyze=$ANALYZE finalize=$FINALIZE out=$OUT repo=$REPO per_class_bound=$PER_CLASS_BOUND session_bound=$SESSION_BOUND"
    md5sum "$EXTRACT" 2>/dev/null | awk '{print "R26-DRY extract_md5", $1}'
    md5sum "$REPLAY" 2>/dev/null | awk '{print "R26-DRY replay_md5", $1}'
    md5sum "$ANALYZE" 2>/dev/null | awk '{print "R26-DRY analyze_md5", $1}'
    md5sum "$FINALIZE" 2>/dev/null | awk '{print "R26-DRY finalize_md5", $1}'
    md5sum "$SO" 2>/dev/null | awk '{print "R26-DRY wheel_so_md5", $1}'
    if [ "$extract_rc" -eq 0 ]; then
        python3 - "$DRY_TMP/shape.json" "$PY" "$REPLAY" "$OUT/raw" "$DRY_BUDGET_BYTES" <<'PY'
import json,sys
from pathlib import Path
shape=json.loads(Path(sys.argv[1]).read_text()); py,replay,out,budget=sys.argv[2:]; budget=int(budget)
ordered=sorted(enumerate(shape['classes']),key=lambda item:item[1]['M']*item[1]['N']*item[1]['K'])
dry_rc=0
for pos,(index,row) in enumerate(ordered):
    sizes=[]
    for key in ('replay_A_shape','replay_B_shape','replay_output_shape'):
        n=1
        for d in row[key]: n*=d
        sizes.append(n*2)
    total=sum(sizes)
    for mode in ('smoke','timed'):
        print('R26-DRY class_index=%d smoke_position=%d mode=%s command="%s %s %s %d %s %s" allocation_bytes=%d budget_bytes=%s'%(index,pos,mode,py,replay,out + '/shape_list.json',pos,mode,out,total,budget))
    if total>budget: dry_rc=1
print('R26-DRY-BUDGET classes=4 per_class_budget_bytes=%s rc=%d'%(budget,dry_rc))
raise SystemExit(dry_rc)
PY
        dry_rc=$?
    else
        dry_rc=$extract_rc
    fi
    echo "R26-DRY-DONE $(date -u +%H:%M:%S) rc=$dry_rc"
    exit "$dry_rc"
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "R26-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT/raw"
SESSION_RAW=$OUT/raw/session.log
echo "R26-START $(date -u +%H:%M:%S) attempt=$ATTEMPT cpu_extract=1 smoke=4 timed=10 per_class_bound=$PER_CLASS_BOUND session_bound=$SESSION_BOUND" > "$SESSION_RAW"
{
    echo "R26-EXTRACT-MD5 $(md5sum "$EXTRACT" | awk '{print $1}')"
    echo "R26-REPLAY-MD5 $(md5sum "$REPLAY" | awk '{print $1}')"
    echo "R26-ANALYZE-MD5 $(md5sum "$ANALYZE" | awk '{print $1}')"
    echo "R26-FINALIZE-MD5 $(md5sum "$FINALIZE" | awk '{print $1}')"
    echo "R26-ROOT-READ-MD5 $(md5sum "$ROOT_READ" | awk '{print $1}')"
    echo "R26-WHEEL-SO-MD5 $(md5sum "$SO" | awk '{print $1}')"
    echo "R26-SHAPE-SOURCE-MD5 $(md5sum "$SHAPE_SOURCE" | awk '{print $1}')"
    echo "R26-CONFIG overrides=none box_name_source=environment"
} >> "$SESSION_RAW"
run_rc=0
python3 "$EXTRACT" "$SHAPE_SOURCE" "$OUT/raw/shape_list.json" > "$OUT/raw/extract.log" 2>&1
extract_rc=$?
echo "R26-EXTRACT rc=$extract_rc" >> "$SESSION_RAW"
if [ "$extract_rc" -ne 0 ]; then run_rc=1; fi
if [ "$extract_rc" -eq 0 ]; then grep -a '^R26-' "$OUT/raw/extract.log" >> "$SESSION_RAW" || true; fi
LOCKED=0
cleanup() {
    if [ "${LOCKED:-0}" = "1" ]; then flock -u 9; LOCKED=0; fi
}
trap cleanup EXIT
if [ "$run_rc" -eq 0 ]; then
    cd "$REPO" || exit 1
    exec 9>"$HOME/gpu.lock.1"
    if ! flock -n 9; then echo "R26-ABORT gpu.lock.1 held by another job" >> "$SESSION_RAW"; exit 1; fi
    LOCKED=1
fi
start_epoch=$(date +%s)
run_arm() {
    pos=$1; mode=$2
    now=$(date +%s)
    if [ $((now-start_epoch)) -ge $((SESSION_BOUND-20)) ]; then
        echo "R26-SESSION-STOP position=$pos mode=$mode reason=session_bound" >> "$SESSION_RAW"
        return 124
    fi
    log="$OUT/raw/${mode}_${pos}.log"
    echo "R26-CLASS-START $(date -u +%H:%M:%S) position=$pos mode=$mode" >> "$SESSION_RAW"
    arm_start=$(date +%s)
    timeout "$PER_CLASS_BOUND" "$PY" "$REPLAY" "$OUT/raw/shape_list.json" "$pos" "$mode" "$OUT/raw" > "$log" 2>&1
    arm_rc=$?
    echo "R26-CLASS-DONE $(date -u +%H:%M:%S) position=$pos mode=$mode rc=$arm_rc elapsed_s=$(( $(date +%s)-arm_start ))" >> "$SESSION_RAW"
    grep -a '^B-R26C' "$log" >> "$SESSION_RAW" || true
    return "$arm_rc"
}
surviving=()
if [ "$run_rc" -eq 0 ]; then
    for pos in 0 1 2 3; do
        if run_arm "$pos" smoke; then surviving+=("$pos"); else run_rc=1; fi
    done
    for pos in "${surviving[@]}"; do
        if ! run_arm "$pos" timed; then run_rc=1; fi
    done
else
    echo "R26-ARMS-SKIPPED extract_rc=$extract_rc" >> "$SESSION_RAW"
fi
echo "R26-ARMS-DONE $(date -u +%H:%M:%S) rc=$run_rc" >> "$SESSION_RAW"
if [ -s "$OUT/raw/shape_list.json" ]; then
    export R26_EXTRACT="$EXTRACT" R26_REPLAY="$REPLAY" R26_ANALYZE="$ANALYZE" R26_SO="$SO"
    python3 "$ANALYZE" "$OUT/raw" > "$OUT/raw/analysis.log" 2>&1
    analysis_rc=$?
    echo "R26-ANALYZE rc=$analysis_rc" >> "$SESSION_RAW"
    if [ "$analysis_rc" -ne 0 ]; then run_rc=1; fi
else
    echo "R26-ANALYZE skipped shape_list_missing=1" >> "$SESSION_RAW"
fi
if [ ! -s "$OUT/raw/analysis.json" ]; then printf '{"status":"RUN_FAILED","run_rc":%d}\n' "$run_rc" > "$OUT/raw/analysis.json"; fi
if [ ! -s "$OUT/raw/terminal.md" ]; then printf '# ROUND 26 terminal\n\nRun failed rc=%d; see session.log and arm logs. No read published.\n' "$run_rc" > "$OUT/raw/terminal.md"; fi
echo "R26-DONE $(date -u +%H:%M:%S) rc=$run_rc" >> "$SESSION_RAW"
python3 "$FINALIZE" "$OUT" "$HOME" "$BOX_NAME" "$EXTRACT" "$REPLAY" "$ANALYZE" "$SO" "$SHAPE_SOURCE" "$run_rc" > "$OUT/raw/finalize.log" 2>&1
finalize_rc=$?
echo "R26-FINALIZE rc=$finalize_rc" >> "$SESSION_RAW"
if [ "$finalize_rc" -ne 0 ]; then run_rc=1; fi
cleanup
trap - EXIT
exit "$run_rc"
