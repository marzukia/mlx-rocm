#!/bin/bash
# P13.2b round 7 (a) (the cloudy 19:18Z ruling: the 0.29 is not yet a number -
# three holes, one session closes them): (i) THE VACUITY TEST (mandatory):
# the captured graph's node count (the [cap] captured N nodes line, the
# end_record dbg print, the MLX_PURE_DEBUG=1) vs the real step's 973. (ii)
# THE SAME-CONTENT CONTROL: the replay and the real-step arms back to back
# on the same wheel, same frozen content, so the walls compare in-session.
# (iii) THE SHAPE DISCLOSURE: the replayed KV length per replayed step
# (frozen) next to the real step's (growing). ONE session, two arms, ~30 s,
# ONE wheel (the so md5 per arm). One dir per attempt (r7a1).
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p132b}
OUT=${OUT-$BASE/r7a$ATTEMPT}
PY=${PY-$HOME/.venvs/mlx-rocm-p13/bin/python}
TOOL=${TOOL-$HOME/llama.cpp/evidence/p13-1218/r7a1_probe.py}
MODEL=models/Phi-4-mini-instruct-q8full
PROMPT=$HOME/mlx-rocm/harness/battery/identity_prompt.txt
if [ "${DRY:-0}" = "1" ]; then
    echo "R7A-DRY py=$PY tool=$TOOL out=$OUT (attempt $ATTEMPT)"
    md5sum "$TOOL" 2>/dev/null | awk '{print "R7A-DRY tool_md5", $1}'
    md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" 2>/dev/null | awk '{print "R7A-DRY wheel_so_md5", $1}'
    echo "R7A-DRY arms: the real step (the base, 30 steps) + the replay (the both, 30 steps), MLX_PURE_DEBUG=1"
    echo "R7A-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "R7A-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT"
echo "R7A-START $(date -u +%H:%M:%S) attempt=$ATTEMPT" > "$OUT/session.log"
md5sum "$TOOL" | awk '{print "R7A-TOOL-MD5 " $1}' >> "$OUT/session.log"
md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" | awk '{print "R7A-WHEEL-SO-MD5 " $1}' >> "$OUT/session.log"
cd "$HOME"
MLX_PURE_DEBUG=1 timeout 300 "$PY" "$TOOL" "$MODEL" "$PROMPT" 30 > "$OUT/phi4_r7a$ATTEMPT.log" 2>&1
rc=$?
echo "R7A-ARM phi4_r7a$ATTEMPT rc=$rc" >> "$OUT/session.log"
# the [cap] node count (the vacuity test, the captured graph's node count)
grep -a "\[cap\] captured\|\[cap\] node types" "$OUT/phi4_r7a$ATTEMPT.log" | head -5 >> "$OUT/session.log"
grep -a "^B-" "$OUT/phi4_r7a$ATTEMPT.log" >> "$OUT/session.log"
echo "R7A-DONE $(date -u +%H:%M:%S)" >> "$OUT/session.log"
