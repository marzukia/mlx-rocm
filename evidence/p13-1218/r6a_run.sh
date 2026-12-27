#!/bin/bash
# P13.2b round 6 (a) (the cloudy 19:09Z ruling: the capture lever is parked;
# the campaign moves to the operation-tax lever; round 6 (a) = measure the
# build cost = the unbounded term): one session, phi4, ~30 steps, ONE wheel
# (the so md5 per arm). The build wall (the model call returning the logits
# array, the lazy graph construction, the CPU side) versus the eval wall
# (the mx.eval, the GPU completion), reported separately, plus the per-step
# node/op count for the same run (the export_to_dot [label count, the
# primitive-op class). That prices the CPU dispatch share directly, with no
# capture in the loop. One dir per attempt (r6a1).
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p132b}
OUT=${OUT-$BASE/r6a$ATTEMPT}
PY=${PY-$HOME/.venvs/mlx-rocm-p13/bin/python}
TOOL=${TOOL-$HOME/llama.cpp/evidence/p13-1218/r6a_buildcost.py}
MODEL=models/Phi-4-mini-instruct-q8full
PROMPT=$HOME/mlx-rocm/harness/battery/identity_prompt.txt
if [ "${DRY:-0}" = "1" ]; then
    echo "R6A-DRY py=$PY tool=$TOOL out=$OUT (attempt $ATTEMPT)"
    md5sum "$TOOL" 2>/dev/null | awk '{print "R6A-DRY tool_md5", $1}'
    md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" 2>/dev/null | awk '{print "R6A-DRY wheel_so_md5", $1}'
    echo "R6A-DRY arm: phi4, 30 steps, no capture in the loop"
    echo "R6A-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "R6A-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT"
echo "R6A-START $(date -u +%H:%M:%S) attempt=$ATTEMPT" > "$OUT/session.log"
md5sum "$TOOL" | awk '{print "R6A-TOOL-MD5 " $1}' >> "$OUT/session.log"
md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" | awk '{print "R6A-WHEEL-SO-MD5 " $1}' >> "$OUT/session.log"
cd "$HOME"
timeout 300 "$PY" "$TOOL" "$MODEL" "$PROMPT" 30 > "$OUT/phi4_buildcost.log" 2>&1
rc=$?
echo "R6A-ARM phi4_buildcost rc=$rc" >> "$OUT/session.log"
grep -a "^B-" "$OUT/phi4_buildcost.log" >> "$OUT/session.log"
echo "R6A-DONE $(date -u +%H:%M:%S)" >> "$OUT/session.log"
