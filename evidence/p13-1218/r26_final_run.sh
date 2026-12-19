#!/bin/bash
# ROUND 26 final attempt: two candidate discriminators, then all-class replay or route close.
set -u
ATTEMPT=${ATTEMPT-3}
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
PER_CLASS_BOUND=60
SESSION_BOUND=240
DRY_BUDGET_BYTES=1000000000
if [ -z "${BOX_NAME:-}" ]; then echo "R26-ABORT BOX_NAME must come from the environment"; exit 1; fi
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
def emit(pos,index,row,sizes,label,alloc,pin,mode,release=0,limit=0,reps=2,warmup=1):
    global dry_rc
    total=sum(sizes)+(2*sizes[1] if alloc=='dequant_owner' else 0)
    live_outputs=sizes[2]*(limit if limit else (1 if release else row['launches_per_rep']))
    command='R26_RUN_LABEL=%s R26_ALLOC_MODE=%s MLX_ROCM_DEQUANT_F32_PIN=%s R26_RELEASE_PER_LAUNCH=%d R26_LAUNCH_LIMIT=%d R26_SMOKE_REPS=%d R26_SMOKE_WARMUP=%d timeout 60 %s %s %s %d %s %s'%(label,alloc,pin,release,limit,reps,warmup,py,replay,out+'/shape_list.json',pos,mode,out)
    print('R26-DRY class_index=%d position=%d label=%s mode=%s alloc=%s pin=%s release_per_launch=%d launch_limit=%d command="%s" allocation_bytes=%d output_live_bytes=%d budget_bytes=%d'%(index,pos,label,mode,alloc,pin,release,limit,command,total,live_outputs,budget))
    if total>budget: dry_rc=1
def sizes_for(row):
    sizes=[]
    for key in ('replay_A_shape','replay_B_shape','replay_output_shape'):
        n=1
        for d in row[key]: n*=d
        sizes.append(n*2)
    return sizes
for pos,(index,row) in enumerate(ordered):
    sizes=sizes_for(row)
    if pos==3:
        emit(pos,index,row,sizes,'candidate_ip_single','zeros','0','smoke',release=1,limit=1,reps=1,warmup=0)
        emit(pos,index,row,sizes,'candidate_ip_per_launch','zeros','0','smoke',release=1,reps=2,warmup=1)
for pos,(index,row) in enumerate(ordered):
    sizes=sizes_for(row)
    emit(pos,index,row,sizes,'candidate_ii','dequant_owner','1','smoke')
    emit(pos,index,row,sizes,'candidate_ip','zeros','0','smoke',release=1)
    emit(pos,index,row,sizes,'timed_per_launch','zeros','0','timed',release=1)
    emit(pos,index,row,sizes,'timed_dequant_owner','dequant_owner','1','timed')
print('R26-DRY-BUDGET classes=4 per_class_budget_bytes=%d rc=%d'%(budget,dry_rc))
raise SystemExit(dry_rc)
PY
        dry_rc=$?
    else
        dry_rc=$extract_rc
    fi
    echo "R26-DRY-DONE $(date -u +%H:%M:%S) rc=$dry_rc"
    exit "$dry_rc"
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then echo "R26-ABORT $OUT exists and is non-empty"; exit 1; fi
mkdir -p "$OUT/raw"
SESSION_RAW=$OUT/raw/session.log
echo "R26-START $(date -u +%H:%M:%S) attempt=$ATTEMPT final_discriminator=1 per_class_bound=$PER_CLASS_BOUND session_bound=$SESSION_BOUND" > "$SESSION_RAW"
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
cleanup() { if [ "${LOCKED:-0}" = "1" ]; then flock -u 9; LOCKED=0; fi; }
trap cleanup EXIT
if [ "$run_rc" -eq 0 ]; then
    cd "$REPO" || exit 1
    exec 9>"$HOME/gpu.lock.1"
    if ! flock -n 9; then echo "R26-ABORT gpu.lock.1 held by another job" >> "$SESSION_RAW"; exit 1; fi
    LOCKED=1
fi
start_epoch=$(date +%s)
run_arm() {
    pos=$1; mode=$2; label=$3; alloc=$4; pin=$5
    release=${6-0}; limit=${7-0}; reps=${8-2}; warmup=${9-1}
    now=$(date +%s)
    if [ $((now-start_epoch)) -ge $((SESSION_BOUND-20)) ]; then
        echo "R26-SESSION-STOP position=$pos label=$label mode=$mode reason=session_bound" >> "$SESSION_RAW"
        return 124
    fi
    log="$OUT/raw/${label}_${mode}_${pos}.log"
    echo "R26-CLASS-START $(date -u +%H:%M:%S) position=$pos label=$label alloc=$alloc pin=$pin mode=$mode" >> "$SESSION_RAW"
    arm_start=$(date +%s)
    R26_RUN_LABEL="$label" R26_ALLOC_MODE="$alloc" MLX_ROCM_DEQUANT_F32_PIN="$pin" R26_RELEASE_PER_LAUNCH="$release" R26_LAUNCH_LIMIT="$limit" R26_SMOKE_REPS="$reps" R26_SMOKE_WARMUP="$warmup" timeout "$PER_CLASS_BOUND" "$PY" "$REPLAY" "$OUT/raw/shape_list.json" "$pos" "$mode" "$OUT/raw" > "$log" 2>&1
    arm_rc=$?
    echo "R26-CLASS-DONE $(date -u +%H:%M:%S) position=$pos label=$label alloc=$alloc pin=$pin mode=$mode rc=$arm_rc elapsed_s=$(( $(date +%s)-arm_start ))" >> "$SESSION_RAW"
    grep -a '^B-R26C' "$log" >> "$SESSION_RAW" || true
    return "$arm_rc"
}
route_closed=0
selected_label=""
timed_label=""
selected_alloc="zeros"
selected_pin="0"
selected_release=0
candidate_ip_ok=1
if [ "$run_rc" -eq 0 ]; then
    if ! run_arm 3 smoke candidate_ip_single zeros 0 1 1 1 0; then candidate_ip_ok=0; fi
    if [ "$candidate_ip_ok" -eq 1 ]; then
        if ! run_arm 3 smoke candidate_ip_per_launch zeros 0 1 0 2 1; then candidate_ip_ok=0; fi
    fi
    if [ "$candidate_ip_ok" -eq 1 ]; then
        selected_label=candidate_ip; timed_label=timed_per_launch; selected_alloc=zeros; selected_pin=0; selected_release=1
    else
        candidate_ii_ok=1
        for pos in 1 3; do
            if ! run_arm "$pos" smoke candidate_ii dequant_owner 1; then candidate_ii_ok=0; fi
        done
        if [ "$candidate_ii_ok" -eq 1 ]; then
            selected_label=candidate_ii; timed_label=timed_dequant_owner; selected_alloc=dequant_owner; selected_pin=1; selected_release=0
        else
            route_closed=1
        fi
    fi
    if [ "$route_closed" -eq 0 ]; then
        selected_ok=1
        for pos in 0 1 2 3; do
            if ! run_arm "$pos" smoke "$selected_label" "$selected_alloc" "$selected_pin" "$selected_release"; then selected_ok=0; fi
        done
        if [ "$selected_ok" -eq 1 ]; then
            for pos in 0 1 2 3; do
                if ! run_arm "$pos" timed "$timed_label" "$selected_alloc" "$selected_pin" "$selected_release"; then selected_ok=0; fi
            done
        fi
        if [ "$selected_ok" -eq 0 ]; then route_closed=1; fi
    fi
else
    route_closed=1
fi
if [ "$route_closed" -eq 1 ]; then run_rc=1; fi
echo "R26-ARMS-DONE $(date -u +%H:%M:%S) rc=$run_rc route_closed=$route_closed" >> "$SESSION_RAW"
if [ -s "$OUT/raw/shape_list.json" ]; then
    export R26_EXTRACT="$EXTRACT" R26_REPLAY="$REPLAY" R26_ANALYZE="$ANALYZE" R26_SO="$SO"
    if [ "$route_closed" -eq 1 ]; then export R26_ROUTE_CLOSED=1; else unset R26_ROUTE_CLOSED; fi
    export R26_SMOKE_LABEL="$selected_label" R26_TIMED_LABEL="$timed_label"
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
