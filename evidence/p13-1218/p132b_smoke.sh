#!/bin/bash
# P13.2b smoke (cloudy control C15, at most ONE smoke session, max 4 runs,
# ~2 min): the A/B/C/D matrix that bisects the a5 spin - the arena or the
# capture. Each arm runs in its own result file (one dir per attempt, the
# session START line inside: the tool's B-0-START). A rc=124 (the timeout)
# is the spin: the last B-line in the arm's file is the hang point.
#   arm D "base"    : neither (the control)
#   arm A "arena"   : the arena armed AFTER the prefill (floor = 0), no capture
#   arm B "capture" : the capture only (no arena) - the discriminating arm
#   arm C "both"    : the a5 shape (the arena + the capture)
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p132b}
OUT=${OUT-$BASE/a$ATTEMPT}
PY=${PY-$HOME/.venvs/mlx-rocm-p13/bin/python}
TOOL=${TOOL-$HOME/llama.cpp/evidence/p13-1218/p132b_diag.py}
MODEL=models/Phi-4-mini-instruct-q8full
PROMPT=$HOME/mlx-rocm/harness/battery/identity_prompt.txt
if [ "${DRY:-0}" = "1" ]; then
    echo "P132B-DRY py=$PY"
    echo "P132B-DRY tool=$TOOL"
    echo "P132B-DRY out=$OUT (attempt $ATTEMPT)"
    md5sum "$TOOL" 2>/dev/null | awk '{print "P132B-DRY tool_md5", $1}'
    md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" 2>/dev/null | awk '{print "P132B-DRY wheel_so_md5", $1}'
    echo "P132B-DRY arms: base (D), arena (A), capture (B), both (C) - each 10 steps, timeout 150"
    echo "P132B-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "P132B-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT"
echo "P132B-START $(date -u +%H:%M:%S) attempt=$ATTEMPT" > "$OUT/session.log"
md5sum "$TOOL" | awk '{print "P132B-TOOL-MD5 " $1}' >> "$OUT/session.log"
md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" | awk '{print "P132B-WHEEL-SO-MD5 " $1}' >> "$OUT/session.log"
for arm in base arena capture both; do
    f="$OUT/${arm}_result.log"
    timeout 150 "$PY" "$TOOL" "$MODEL" "$PROMPT" "$arm" 10 > "$f" 2>&1
    rc=$?
    echo "P132B-ARM $arm rc=$rc (124 = the timeout = the spin; the last B-line = the hang point)" >> "$OUT/session.log"
    grep -a "^B-" "$f" >> "$OUT/session.log"
done
echo "P132B-DONE $(date -u +%H:%M:%S)" >> "$OUT/session.log"
