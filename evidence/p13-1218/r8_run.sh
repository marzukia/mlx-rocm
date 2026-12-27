#!/bin/bash
# P13.2b round 8 (the cloudy ROUND 7 ruling: the 191x is STRUCK by the
# banked log's own timestamps; the dispatch-tax story dies; the 11.8 ms
# candidate = the recorded logits re-evaluated at the token derivation).
# ONE session, two arms (ARM1 the real step, ARM2 the replay), ~60 s,
# ONE wheel (the so md5 per arm), the session START inside. Both arms
# report the WHOLE-STEP CADENCE the same way (start-of-step-N to
# start-of-step-N+1, the median + the total/step-count side by side) +
# the sub-region prints (the build/eval/argmax; the replay/argmax).
# GATE, pre-registered: an arm's sub-regions must sum to within 10% of
# its own whole-step cadence, or the accounting is broken and the run
# yields no comparison. One dir per attempt (r8a<attempt>); the per-run
# result file is named by the run it belongs to (phi4_r8a<attempt>.log -
# the C15 nit from the ROUND 7 ruling: the r7a2 dir carried the
# attempt-1 name phi4_r7a1.log).
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p132b}
OUT=${OUT-$BASE/r8a$ATTEMPT}
PY=${PY-$HOME/.venvs/mlx-rocm-p13/bin/python}
TOOL=${TOOL-$HOME/llama.cpp/evidence/p13-1218/r8_probe.py}
MODEL=models/Phi-4-mini-instruct-q8full
PROMPT=$HOME/mlx-rocm/harness/battery/identity_prompt.txt
if [ "${DRY:-0}" = "1" ]; then
    echo "R8-DRY py=$PY tool=$TOOL out=$OUT (attempt $ATTEMPT)"
    md5sum "$TOOL" 2>/dev/null | awk '{print "R8-DRY tool_md5", $1}'
    md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" 2>/dev/null | awk '{print "R8-DRY wheel_so_md5", $1}'
    echo "R8-DRY arms: the real step (the base, 30 steps) + the replay (the both, 30 steps), the whole-step cadence both arms, the 10% sum gate"
    echo "R8-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "R8-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT"
echo "R8-START $(date -u +%H:%M:%S) attempt=$ATTEMPT" > "$OUT/session.log"
md5sum "$TOOL" | awk '{print "R8-TOOL-MD5 " $1}' >> "$OUT/session.log"
md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" | awk '{print "R8-WHEEL-SO-MD5 " $1}' >> "$OUT/session.log"
cd "$HOME"
MLX_PURE_DEBUG=1 timeout 300 "$PY" "$TOOL" "$MODEL" "$PROMPT" 30 > "$OUT/phi4_r8a$ATTEMPT.log" 2>&1
rc=$?
echo "R8-ARM phi4_r8a$ATTEMPT rc=$rc" >> "$OUT/session.log"
grep -a "\[cap\] captured\|\[cap\] node types" "$OUT/phi4_r8a$ATTEMPT.log" | head -5 >> "$OUT/session.log"
grep -a "^B-" "$OUT/phi4_r8a$ATTEMPT.log" >> "$OUT/session.log"
echo "R8-DONE $(date -u +%H:%M:%S)" >> "$OUT/session.log"
