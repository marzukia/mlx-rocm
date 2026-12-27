#!/bin/bash
# ROUND 38C runner: one strict N=420 card, one GPU holder.
set -u
BASE=${BASE-$HOME/tmp-r29}
OUT=${OUT-$BASE/r38ca1}
RAW=$OUT/raw
REPO=${REPO-$HOME/r23-worktree}
PY=${PY-$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/bin/python}
MODEL_SRC=${R38C_MODEL_SRC-}
HERE=$REPO/evidence/p13-1218
if [ -z "${BOX_NAME:-}" ]; then echo "R38C-ABORT BOX_NAME must come from the environment"; exit 2; fi
if [ -z "$MODEL_SRC" ] || [ ! -d "$MODEL_SRC" ]; then echo "R38C-ABORT model directory missing"; exit 2; fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo "R38C-ABORT $OUT exists and is non-empty"; exit 2; fi
export TMPDIR=$BASE/tmp
ulimit -c 0
if [ "${DRY:-0}" = 1 ]; then
    echo "R38C-DRY out=$OUT repo=$REPO model=$MODEL_SRC cap_s=60"
    md5sum "$HERE/r38c_probe.py" "$HERE/r38c_analyze.py" "$HERE/r35b_r38_finalize.py"
    echo "R38C-DRY arms=cold-420x4,warm-420x4 threshold=2048"
    echo "R38C-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
mkdir -p "$RAW" "$BASE/tmp"
SESSION=$RAW/session.log
echo "R38C-START $(date -u +%H:%M:%S) out=$OUT box=$BOX_NAME cap_s=60" > "$SESSION"
{
    echo "R38C-PROBE-MD5 $(md5sum "$HERE/r38c_probe.py" | awk '{print $1}')"
    echo "R38C-ANALYZE-MD5 $(md5sum "$HERE/r38c_analyze.py" | awk '{print $1}')"
    echo "R38C-WHEEL-SO-MD5 $(md5sum "$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx/lib/libmlx.so" | awk '{print $1}')"
    echo "R38C-PROMPT-SHA256 $(sha256sum "$REPO/harness/battery/identity_prompt.txt" | awk '{print $1}')"
} >> "$SESSION"
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then echo "R38C-ABORT gpu.lock.1 held" >> "$SESSION"; exit 3; fi
LOCKED=1
cleanup() { if [ "${LOCKED:-0}" = 1 ]; then flock -u 9; LOCKED=0; fi; }
trap cleanup EXIT
run_rc=0
env -u MLX_ROCM_QMM_DEQUANT_M_THRESHOLD -u MLX_ROCM_WMMA_QMM "$PY" "$HERE/r38c_probe.py" cold "$MODEL_SRC" "$RAW" > "$RAW/cold_probe.log" 2>&1
coldrc=$?
echo "R38C-COLD-DONE $(date -u +%H:%M:%S) rc=$coldrc" >> "$SESSION"
if [ "$coldrc" -ne 0 ]; then run_rc=1; fi
if [ "$run_rc" -eq 0 ]; then
    env MLX_ROCM_QMM_DEQUANT_M_THRESHOLD=2048 MLX_ROCM_WMMA_QMM=0 "$PY" "$HERE/r38c_probe.py" warm "$MODEL_SRC" "$RAW" > "$RAW/warm_probe.log" 2>&1
    warmrc=$?
    echo "R38C-WARM-DONE $(date -u +%H:%M:%S) rc=$warmrc" >> "$SESSION"
    if [ "$warmrc" -ne 0 ]; then run_rc=1; fi
fi
if [ "$run_rc" -eq 0 ]; then
    "$PY" "$HERE/r38c_analyze.py" "$RAW" "$OUT" > "$RAW/analyze.log" 2>&1
    analyzerc=$?
    echo "R38C-ANALYZE-RC rc=$analyzerc" >> "$SESSION"
    if [ "$analyzerc" -ne 0 ]; then run_rc=1; fi
else
    printf '{"status":"GATE_FAIL","reason":"earlier probe failed"}\n' > "$OUT/analysis.json"
    printf '# ROUND 38C terminal\n\nSTATUS: GATE_FAIL. Earlier probe failed; see session.log.\n' > "$OUT/terminal.md"
fi
echo "R38C-DONE $(date -u +%H:%M:%S) rc=$run_rc" >> "$SESSION"
"$PY" "$HERE/r35b_r38_finalize.py" "$OUT" > "$RAW/finalize.log" 2>&1
finalize_rc=$?
echo "R38C-FINALIZE-RC rc=$finalize_rc" >> "$SESSION"
if [ "$finalize_rc" -ne 0 ]; then run_rc=1; fi
cleanup
trap - EXIT
exit "$run_rc"
