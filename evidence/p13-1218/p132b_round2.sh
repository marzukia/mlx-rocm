#!/bin/bash
# P13.2b round 2 (cloudy ruling 16:55Z, bounded, ONE run): bisect the WAIT
# SITE, not the mechanism. The S1-S6 prints ride in CommandEncoder::synchronize()
# behind MLX_PURE_DEBUG (the C++ commit; the [sync] lines land in the arm log's
# stderr). One capture arm, phi4, 10 steps, ~40 s of card, the B-lines per run
# in a new dir, run by path. The last print before the spin names the site:
#   S1 only          -> the first hipStreamSynchronize (device.cpp:1130) blocks
#   S2 rc != 0       -> it returns an error under capture, the wait proceeds
#   S1-S4, no S5     -> f.wait() (the worker/bypass accounting, worker.cpp:39-76)
#   S1-S5, no S6     -> the second hipStreamSynchronize (device.cpp:1136) blocks
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p132b}
OUT=${OUT-$BASE/r2a$ATTEMPT}
PY=${PY-$HOME/.venvs/mlx-rocm-p13/bin/python}
TOOL=${TOOL-$HOME/llama.cpp/evidence/p13-1218/p132b_diag.py}
MODEL=models/Phi-4-mini-instruct-q8full
PROMPT=$HOME/mlx-rocm/harness/battery/identity_prompt.txt
if [ "${DRY:-0}" = "1" ]; then
    echo "P132B-R2-DRY py=$PY"
    echo "P132B-R2-DRY tool=$TOOL"
    echo "P132B-R2-DRY out=$OUT (attempt $ATTEMPT)"
    md5sum "$TOOL" 2>/dev/null | awk '{print "P132B-R2-DRY tool_md5", $1}'
    md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" 2>/dev/null | awk '{print "P132B-R2-DRY wheel_so_md5", $1}'
    echo "P132B-R2-DRY arm: capture, phi4, 10 steps, MLX_PURE_DEBUG=1, timeout 150"
    echo "P132B-R2-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "P132B-R2-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT"
echo "P132B-R2-START $(date -u +%H:%M:%S) attempt=$ATTEMPT" > "$OUT/session.log"
md5sum "$TOOL" | awk '{print "P132B-R2-TOOL-MD5 " $1}' >> "$OUT/session.log"
md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" | awk '{print "P132B-R2-WHEEL-SO-MD5 " $1}' >> "$OUT/session.log"
MLX_PURE_DEBUG=1 timeout 150 "$PY" "$TOOL" "$MODEL" "$PROMPT" "capture" 10 > "$OUT/capture_result.log" 2>&1
rc=$?
echo "P132B-R2-ARM capture rc=$rc (124 = the timeout = the spin; the last [sync] line before the spin = the wait site)" >> "$OUT/session.log"
grep -a "^B-\|^\[sync\]" "$OUT/capture_result.log" >> "$OUT/session.log"
echo "P132B-R2-DONE $(date -u +%H:%M:%S)" >> "$OUT/session.log"
