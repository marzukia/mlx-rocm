#!/bin/bash
# R264 paired ON/OFF reading-board runner. One attempt, eight sequential processes.
set -u
REPO=${REPO:?"REPO is required"}
OUT=${OUT:?"OUT is required"}
PY=${PY-$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/bin/python}
BOX_NAME=${BOX_NAME:-}
MODEL_SRC=${MODEL_SRC-$HOME/models/Phi-4-mini-instruct-q8full}
SO=$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx/lib/libmlx.so
CANDIDATE_SO=/var/tmp/r230-lane/python/mlx/lib/libmlx.so
GENERATE=$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx_lm/generate.py
CACHE=$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx_lm/models/cache.py
BOARD=$REPO/evidence/p13-1218/reading_board.py
BOARD_RUN=$REPO/evidence/p13-1218/reading_board_run.sh
BOARD_FINALIZE=$REPO/evidence/p13-1218/reading_board_finalize.py
WRAPPER=$REPO/scripts/r267_probe.py
R267_RUNNER=$(readlink -f "$0")
R267_FINALIZE=$REPO/scripts/r267_finalize.py
BRIEF=$REPO/evidence/p13-1218/briefs/r267.md
LOCK_PATH=${LOCK_PATH-/var/tmp/gpu.lock.1}
EXPECTED_SO=7f741814096164ab1883328c11882965
EXPECTED_GENERATE=b6d0fc6763a7cabedff830e8ea7ab1e7
EXPECTED_CACHE=b42ec192015b9ec61f8645eed49922f7
SPECS="p1:2c9dfd4e5611b5defd39e3d745d4c95d:candidate
p2:7f741814096164ab1883328c11882965:board
p3:2c9dfd4e5611b5defd39e3d745d4c95d:candidate
p4:7f741814096164ab1883328c11882965:board"
if [ -z "$BOX_NAME" ]; then
    echo "R267-ABORT BOX_NAME must come from the environment"
    exit 1
fi
export BOX_NAME TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1 RB_REPO="$REPO"
record_head=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || printf 'unknown')
check_tracked() {
    label=$1
    path=$2
    rel=$3
    runtime=$(md5sum "$path" 2>/dev/null | awk '{print $1}')
    tracked=$(git -C "$REPO" show "HEAD:$rel" 2>/dev/null | md5sum | awk '{print $1}')
    match=false
    if [ -n "$runtime" ] && [ "$runtime" = "$tracked" ]; then match=true; fi
    echo "R267-EXECUTED label=$label path=$path md5=$runtime tracked_md5=$tracked head=$record_head match=$match"
    if [ "$match" != true ]; then
        git -C "$REPO" diff HEAD -- "$rel" 2>/dev/null || true
    fi
    [ "$match" = true ]
}
if [ "${DRY:-0}" = "1" ]; then
    echo "R267-DRY repo=$REPO out=$OUT py=$PY model=$MODEL_SRC lock=$LOCK_PATH hard_stop=300 attempts=1"
    dry_rc=0
    for item in \
        "board:$BOARD:evidence/p13-1218/reading_board.py" \
        "board_run:$BOARD_RUN:evidence/p13-1218/reading_board_run.sh" \
        "board_finalize:$BOARD_FINALIZE:evidence/p13-1218/reading_board_finalize.py" \
        "wrapper:$WRAPPER:scripts/r267_probe.py" \
        "runner:$R267_RUNNER:scripts/r267_run.sh" \
        "finalizer:$R267_FINALIZE:scripts/r267_finalize.py" \
        "brief:$BRIEF:evidence/p13-1218/briefs/r267.md"; do
        IFS=: read -r label path rel <<< "$item"
        check_tracked "$label" "$path" "$rel" || dry_rc=1
    done
    if [ "$(md5sum "$SO" 2>/dev/null | awk '{print $1}')" != "$EXPECTED_SO" ]; then dry_rc=1; fi
    if [ "$(md5sum "$CANDIDATE_SO" 2>/dev/null | awk '{print $1}')" != "2c9dfd4e5611b5defd39e3d745d4c95d" ]; then dry_rc=1; fi
    if [ "$(md5sum "$GENERATE" 2>/dev/null | awk '{print $1}')" != "$EXPECTED_GENERATE" ]; then dry_rc=1; fi
    if [ "$(md5sum "$CACHE" 2>/dev/null | awk '{print $1}')" != "$EXPECTED_CACHE" ]; then dry_rc=1; fi
    bytes=$(find -L "$MODEL_SRC" -name '*.safetensors' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {print s+0}')
    echo "R267-DRY model_weight_bytes=$bytes budget_bytes=12000000000"
    if [ "$bytes" -eq 0 ] || [ "$bytes" -gt 12000000000 ]; then dry_rc=1; fi
    while IFS=: read -r pid wheel arm; do
        echo "R267-DRY PROCESS pid=$pid wheel=$wheel arm=$arm release=0 gen_tokens=0 command=\"$PY $WRAPPER phi4-mini $MODEL_SRC $OUT/$pid\""
    done <<EOF
$SPECS
EOF
    echo "R267-DRY-DONE rc=$dry_rc"
    exit "$dry_rc"
fi
if [ -e "$OUT" ]; then
    echo "R267-ABORT OUT already exists; one attempt only"
    exit 1
fi
mkdir -p "$OUT"
SESSION_RAW=$OUT/session.log
EXECUTED_BLOCK=$OUT/executed.log
: > "$EXECUTED_BLOCK"
echo "R267-START $(date -u +%H:%M:%S) attempt=1 processes=4 hard_stop=300 model=phi4-mini" > "$SESSION_RAW"
{
    echo "R267-BRIEF-MD5 $(md5sum "$BRIEF" | awk '{print $1}')"
    echo "R267-WHEEL-SO-MD5 $(md5sum "$SO" | awk '{print $1}')"
    echo "R267-GENERATE-PY-MD5 $(md5sum "$GENERATE" | awk '{print $1}')"
    echo "R267-CACHE-PY-MD5 $(md5sum "$CACHE" | awk '{print $1}')"
    echo "R267-CONFIG release=0 gen_tokens=0 reps=10 cold_excluded=1 lock=$LOCK_PATH"
} >> "$SESSION_RAW"
if [ "$(md5sum "$SO" | awk '{print $1}')" != "$EXPECTED_SO" ] || [ "$(md5sum "$GENERATE" | awk '{print $1}')" != "$EXPECTED_GENERATE" ] || [ "$(md5sum "$CACHE" | awk '{print $1}')" != "$EXPECTED_CACHE" ]; then
    echo "R267-ABORT installed digest mismatch" >> "$SESSION_RAW"
    exit 1
fi
record_executed() {
    local line rc
    line=$(check_tracked "$@")
    rc=$?
    printf '%s\n' "$line" | tee -a "$EXECUTED_BLOCK" "$SESSION_RAW"
    return "$rc"
}
instrument_rc=0
for item in \
    "board:$BOARD:evidence/p13-1218/reading_board.py" \
    "board_run:$BOARD_RUN:evidence/p13-1218/reading_board_run.sh" \
    "board_finalize:$BOARD_FINALIZE:evidence/p13-1218/reading_board_finalize.py" \
    "wrapper:$WRAPPER:scripts/r267_probe.py" \
    "runner:$R267_RUNNER:scripts/r267_run.sh" \
    "finalizer:$R267_FINALIZE:scripts/r267_finalize.py" \
    "brief:$BRIEF:evidence/p13-1218/briefs/r267.md"; do
    IFS=: read -r label path rel <<< "$item"
    record_executed "$label" "$path" "$rel" || instrument_rc=1
done
if [ "$instrument_rc" -ne 0 ]; then
    echo "R267-ABORT tracked instrument mismatch head=$record_head" | tee -a "$EXECUTED_BLOCK" "$SESSION_RAW"
    exit 1
fi
cd "$REPO" || exit 1
exec 9>"$LOCK_PATH"
if ! flock -n 9; then
    echo "R267-ABORT $LOCK_PATH held by another job" >> "$SESSION_RAW"
    exit 1
fi
LOCKED=1
cleanup() {
    if [ "${LOCKED:-0}" = "1" ]; then
        flock -u 9
        LOCKED=0
    fi
}
trap cleanup EXIT
run_rc=0
start_epoch=$(date +%s)
while IFS=: read -r pid wheel arm; do
    now=$(date +%s)
    if [ $((now-start_epoch)) -ge 300 ]; then
        echo "R267-STOP pid=$pid reason=hard_stop" >> "$SESSION_RAW"
        run_rc=1
        break
    fi
    mkdir -p "$OUT/$pid"
    : > "$OUT/$pid.log"
    cat "$EXECUTED_BLOCK" > "$OUT/$pid.log"
    if [ "$arm" = candidate ]; then pyroot=/var/tmp/r230-lane/python; else pyroot=; fi
    echo "R267-PROCESS-START pid=$pid wheel=$wheel arm=$arm release=0 gen_tokens=0" | tee -a "$OUT/$pid.log" "$SESSION_RAW"
    R264_RELEASE=0 R264_GEN_TOKENS=0 R264_PROCESS_ID="$pid" R264_ARM="$arm" R267_EXPECTED_SO_MD5="$wheel" \
        PYTHONPATH="$pyroot" RB_REPO="$REPO" RB_REPS=10 TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1 \
        timeout 60 "$PY" "$WRAPPER" phi4-mini "$MODEL_SRC" "$OUT/$pid" >> "$OUT/$pid.log" 2>&1
    face_rc=$?
    if [ -f "$OUT/$pid/phi4-mini.json" ]; then
        cp "$OUT/$pid/phi4-mini.json" "$OUT/$pid.json"
    fi
    echo "R267-PROCESS-DONE pid=$pid rc=$face_rc" | tee -a "$OUT/$pid.log" "$SESSION_RAW"
    grep -a '^B-RB' "$OUT/$pid.log" >> "$SESSION_RAW" || true
    if [ "$face_rc" -ne 0 ]; then
        run_rc=1
        break
    fi
done <<EOF
$SPECS
EOF
end_epoch=$(date +%s)
elapsed=$((end_epoch-start_epoch))
echo "R267-DONE $(date -u +%H:%M:%S) active_card_elapsed_s=$elapsed run_rc=$run_rc" >> "$SESSION_RAW"
python3 "$R267_FINALIZE" "$OUT" "$run_rc" > "$OUT/finalize.log" 2>&1
finalize_rc=$?
if [ "$finalize_rc" -ne 0 ]; then run_rc=1; fi
cleanup
trap - EXIT
exit "$run_rc"
