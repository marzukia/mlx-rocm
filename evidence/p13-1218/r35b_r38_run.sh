#!/bin/bash
# ROUND 35B/38 runner: one combined card, one GPU holder.
set -u
BASE=${BASE-$HOME/tmp-r29}
OUT=${OUT-$BASE/r35b38a1}
RAW=$OUT/raw
REPO=${REPO-$HOME/r23-worktree}
PY=${PY-$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/bin/python}
MODEL_SRC=${R35B38_MODEL_SRC-}
GGUF=${R35B38_GGUF-}
LLAMA=${LLAMA_CLI-$HOME/llama.cpp/build-rocm/bin/llama-cli}
HERE=$REPO/evidence/p13-1218
if [ -z "${BOX_NAME:-}" ]; then echo "R35B38-ABORT BOX_NAME must come from the environment"; exit 2; fi
if [ -z "$MODEL_SRC" ] || [ ! -d "$MODEL_SRC" ]; then echo "R35B38-ABORT model directory missing"; exit 2; fi
if [ -z "$GGUF" ] || [ ! -f "$GGUF" ]; then echo "R35B38-ABORT GGUF missing"; exit 2; fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo "R35B38-ABORT $OUT exists and is non-empty"; exit 2; fi
export TMPDIR=$BASE/tmp
ulimit -c 0
if [ "${DRY:-0}" = 1 ]; then
    echo "R35B38-DRY out=$OUT repo=$REPO model=$MODEL_SRC gguf=$GGUF"
    md5sum "$HERE/r35b_probe.py" "$HERE/r38_probe.py" "$HERE/r38_analyze.py" "$HERE/r35b_r38_finalize.py"
    echo "R35B38-DRY arms=r35b-420,r38-cold-978,r38-warm-978 cap_s=180"
    echo "R35B38-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
mkdir -p "$RAW" "$BASE/tmp"
SESSION=$RAW/session.log
echo "R35B38-START $(date -u +%H:%M:%S) out=$OUT box=$BOX_NAME cap_s=180" > "$SESSION"
{
    echo "R35B38-PROBE-MD5 $(md5sum "$HERE/r35b_probe.py" | awk '{print $1}')"
    echo "R35B38-R38-PROBE-MD5 $(md5sum "$HERE/r38_probe.py" | awk '{print $1}')"
    echo "R35B38-ANALYZE-MD5 $(md5sum "$HERE/r38_analyze.py" | awk '{print $1}')"
    echo "R35B38-WHEEL-SO-MD5 $(md5sum "$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx/lib/libmlx.so" | awk '{print $1}')"
    echo "R35B38-PROMPT-SHA256 $(sha256sum "$REPO/harness/battery/identity_prompt.txt" | awk '{print $1}')"
} >> "$SESSION"
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then echo "R35B38-ABORT gpu.lock.1 held" >> "$SESSION"; exit 3; fi
LOCKED=1
cleanup() { if [ "${LOCKED:-0}" = 1 ]; then flock -u 9; LOCKED=0; fi; }
trap cleanup EXIT
run_rc=0
LLAMA_CLI=$LLAMA "$PY" "$HERE/r35b_probe.py" "$MODEL_SRC" "$RAW" "$GGUF" > "$RAW/r35b_probe.log" 2>&1
r35rc=$?
echo "R35B-DONE $(date -u +%H:%M:%S) rc=$r35rc" >> "$SESSION"
if [ "$r35rc" -ne 0 ]; then run_rc=1; fi
if [ "$run_rc" -eq 0 ]; then
    "$PY" "$HERE/r38_probe.py" cold "$MODEL_SRC" "$RAW" > "$RAW/cold_probe.log" 2>&1
    coldrc=$?
    echo "R38-COLD-DONE $(date -u +%H:%M:%S) rc=$coldrc" >> "$SESSION"
    if [ "$coldrc" -ne 0 ]; then run_rc=1; fi
fi
if [ "$run_rc" -eq 0 ]; then
    "$PY" "$HERE/r38_probe.py" warm "$MODEL_SRC" "$RAW" > "$RAW/warm_probe.log" 2>&1
    warmrc=$?
    echo "R38-WARM-DONE $(date -u +%H:%M:%S) rc=$warmrc" >> "$SESSION"
    if [ "$warmrc" -ne 0 ]; then run_rc=1; fi
fi
if [ "$run_rc" -eq 0 ]; then
    "$PY" "$HERE/r38_analyze.py" "$RAW" "$OUT" > "$RAW/analyze.log" 2>&1
    analyzerc=$?
    echo "R38-ANALYZE-RC rc=$analyzerc" >> "$SESSION"
    if [ "$analyzerc" -ne 0 ]; then run_rc=1; fi
else
    printf '{"status":"GATE_FAIL","reason":"earlier probe failed"}\n' > "$OUT/analysis.json"
    printf '# ROUND 35B/38 terminal\n\nSTATUS: GATE_FAIL. Earlier probe failed; see session.log.\n' > "$OUT/terminal.md"
fi
echo "R35B38-DONE $(date -u +%H:%M:%S) rc=$run_rc" >> "$SESSION"
"$PY" "$HERE/r35b_r38_finalize.py" "$OUT" > "$RAW/finalize.log" 2>&1
finalize_rc=$?
echo "R35B38-FINALIZE-RC rc=$finalize_rc" >> "$SESSION"
if [ "$finalize_rc" -ne 0 ]; then run_rc=1; fi
cleanup
trap - EXIT
exit "$run_rc"
