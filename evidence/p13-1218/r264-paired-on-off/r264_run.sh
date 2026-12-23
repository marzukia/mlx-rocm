#!/bin/bash
# R264 paired phi4-mini ON/OFF runner; one attempt and a 300 s active-card stop.
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/var/tmp/r264-paired-on-off}
OUT=${OUT-$BASE/attempt$ATTEMPT}
REPO=${REPO-/var/tmp/r264-repo}
PY=${PY-/home/andryo/.venvs/mlx-rocm-r20-cpp-6312ad6/bin/python}
PROBE=$REPO/evidence/p13-1218/r264-paired-on-off/r264_probe.py
FINALIZE=$REPO/evidence/p13-1218/r264-paired-on-off/r264_finalize.py
BRIEF=$REPO/evidence/p13-1218/briefs/r264.md
MODEL_SRC=${MODEL_SRC-$HOME/models/Phi-4-mini-instruct-q8full}
LOCK_PATH=${LOCK_PATH-/var/tmp/gpu.lock.1}
PER_PROCESS_BOUND=${PER_PROCESS_BOUND-60}
SESSION_BOUND=${SESSION_BOUND-300}
EXPECTED_BOARD=9b371a8ca64586f119482ec79b8ee90f
EXPECTED_RUNNER=388d9e7c01679c26268bb454c6d19fd4
EXPECTED_FINALIZER=c2bd9f850f2b2c4189cf3b4cc7631c7f
EXPECTED_BRIEF=ab940f317e93c283d0ca408de11ebfd1
if [ "${DRY-0}" = "1" ]; then
    dry_rc=0
    for f in "$PY" "$PROBE" "$FINALIZE" "$BRIEF" "$REPO/evidence/p13-1218/reading_board.py" "$REPO/evidence/p13-1218/reading_board_run.sh" "$REPO/evidence/p13-1218/reading_board_finalize.py"; do
        if [ ! -e "$f" ]; then echo "R264-DRY-MISSING $f"; dry_rc=1; fi
    done
    for f in "$REPO/evidence/p13-1218/reading_board.py" "$REPO/evidence/p13-1218/reading_board_run.sh" "$REPO/evidence/p13-1218/reading_board_finalize.py" "$BRIEF"; do
        [ -f "$f" ] && md5sum "$f"
    done
    i=1
    while read -r release gen; do
        echo "R264-DRY-COMMAND process=p$i release=$release gen_tokens=$gen command=\"$PY $PROBE p$i $MODEL_SRC $OUT $release $gen\""
        i=$((i+1))
    done <<'SETTINGS'
1 0
0 0
1 0
0 0
1 0
0 0
1 8
0 8
SETTINGS
    echo "R264-DRY-DONE rc=$dry_rc processes=8 session_bound=$SESSION_BOUND"
    exit "$dry_rc"
fi
for f in "$PY" "$PROBE" "$FINALIZE" "$BRIEF" "$REPO/evidence/p13-1218/reading_board.py" "$REPO/evidence/p13-1218/reading_board_run.sh" "$REPO/evidence/p13-1218/reading_board_finalize.py"; do
    if [ ! -e "$f" ]; then echo "R264-ABORT missing $f"; exit 1; fi
done
for pair in "reading_board.py:$EXPECTED_BOARD" "reading_board_run.sh:$EXPECTED_RUNNER" "reading_board_finalize.py:$EXPECTED_FINALIZER"; do
    file=${pair%%:*}; expected=${pair#*:}
    actual=$(md5sum "$REPO/evidence/p13-1218/$file" | awk '{print $1}')
    if [ "$actual" != "$expected" ]; then echo "R264-ABORT instrument-mismatch file=$file actual=$actual expected=$expected"; exit 1; fi
done
brief_actual=$(md5sum "$BRIEF" | awk '{print $1}')
if [ "$brief_actual" != "$EXPECTED_BRIEF" ]; then echo "R264-ABORT brief-mismatch actual=$brief_actual expected=$EXPECTED_BRIEF"; exit 1; fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo "R264-ABORT output-exists $OUT"; exit 1; fi
mkdir -p "$OUT"
SESSION_RAW=$OUT/session.log
start_epoch=$(date +%s)
record_head=${RECORD_HEAD-unknown}
{
    echo "R264-START $(date -u +%H:%M:%S) attempt=$ATTEMPT processes=8 session_bound=$SESSION_BOUND record_head=$record_head brief_md5=$brief_actual"
    md5sum "$PROBE" "$FINALIZE" "$REPO/evidence/p13-1218/reading_board.py" "$REPO/evidence/p13-1218/reading_board_run.sh" "$REPO/evidence/p13-1218/reading_board_finalize.py"
} > "$SESSION_RAW"
exec 9>"$LOCK_PATH"
if ! flock -n 9; then echo "R264-ABORT lock-held $LOCK_PATH" | tee -a "$SESSION_RAW"; exit 1; fi
locked=1
cleanup() { if [ "${locked:-0}" = "1" ]; then flock -u 9; locked=0; fi; }
trap cleanup EXIT
run_rc=0
process_index=1
while read -r release gen; do
    now=$(date +%s)
    elapsed=$((now-start_epoch))
    if [ "$elapsed" -ge "$SESSION_BOUND" ]; then
        echo "R264-SESSION-STOP elapsed_s=$elapsed" | tee -a "$SESSION_RAW"
        run_rc=1
        break
    fi
    pid=p$process_index
    echo "R264-PROCESS-START process=$pid release=$release gen_tokens=$gen elapsed_s=$elapsed" | tee -a "$SESSION_RAW"
    timeout "$PER_PROCESS_BOUND" "$PY" "$PROBE" "$pid" "$MODEL_SRC" "$OUT" "$release" "$gen" > "$OUT/$pid.log" 2>&1
    rc=$?
    echo "R264-PROCESS-DONE process=$pid rc=$rc elapsed_s=$(( $(date +%s)-start_epoch ))" | tee -a "$SESSION_RAW"
    grep -a -E 'R264-CALL-ENV|R264-ENV|R264-RESULT|RB-STEADY|RB-FACE-DONE' "$OUT/$pid.log" >> "$SESSION_RAW" || true
    if [ "$rc" -ne 0 ]; then run_rc=1; break; fi
    process_index=$((process_index+1))
done <<'SETTINGS'
1 0
0 0
1 0
0 0
1 0
0 0
1 8
0 8
SETTINGS
python3 "$FINALIZE" "$OUT" > "$OUT/finalize.log" 2>&1
finalize_rc=$?
echo "R264-FINALIZE rc=$finalize_rc" | tee -a "$SESSION_RAW"
if [ "$finalize_rc" -ne 0 ]; then run_rc=1; fi
echo "R264-SESSION-DONE rc=$run_rc active_card_elapsed_s=$(( $(date +%s)-start_epoch ))" | tee -a "$SESSION_RAW"
cleanup
trap - EXIT
exit "$run_rc"
