#!/bin/bash
# P13.2b round 11 (the cloudy ROUND 10 ruling, the in-band coverage run,
# ~2 min, one arm, one process, one wheel): the leaf-level wrap set
# (KV 192 + the SWIGLU compiled chain 32 + the small class) -> the 583/583
# op coverage target. The gates (the pre-registration): op coverage 583/583
# AND the corrected partition inside 85-100% of the un-instrumented wall,
# else SHAPE-ONLY, no budget; both columns, the floor re-derived over the
# 583 wrapped calls with the arithmetic on the line; the wall pair printed
# first; the stream sha; NO speed sentence. One dir per attempt
# (r11a<attempt>); the per-run result file is named by the run it belongs
# to (phi4_r11a<attempt>.log - the C15 class, the per-run naming).
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p132b}
OUT=${OUT-$BASE/r11a$ATTEMPT}
PY=${PY-$HOME/.venvs/mlx-rocm-p13/bin/python}
TOOL=${TOOL-$HOME/llama.cpp/evidence/p13-1218/r11_probe.py}
MODEL=models/Phi-4-mini-instruct-q8full
PROMPT=$HOME/mlx-rocm/harness/battery/identity_prompt.txt
if [ "${DRY:-0}" = "1" ]; then
    echo "R11-DRY py=$PY tool=$TOOL out=$OUT (attempt $ATTEMPT)"
    md5sum "$TOOL" 2>/dev/null | awk '{print "R11-DRY tool_md5", $1}'
    md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" 2>/dev/null | awk '{print "R11-DRY wheel_so_md5", $1}'
    echo "R11-DRY arms: the dot histogram (the label-to-class mapping source) + the un-instrumented wall + the instrumented wall (the leaf-level wrap set, the 583/583 target) + the [cap] counter (the same run)"
    echo "R11-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "R11-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT"
echo "R11-START $(date -u +%H:%M:%S) attempt=$ATTEMPT" > "$OUT/session.log"
md5sum "$TOOL" | awk '{print "R11-TOOL-MD5 " $1}' >> "$OUT/session.log"
md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" | awk '{print "R11-WHEEL-SO-MD5 " $1}' >> "$OUT/session.log"
cd "$HOME"
MLX_PURE_DEBUG=1 timeout 600 "$PY" "$TOOL" "$MODEL" "$PROMPT" > "$OUT/phi4_r11a$ATTEMPT.log" 2>&1
rc=$?
echo "R11-ARM phi4_r11a$ATTEMPT rc=$rc" >> "$OUT/session.log"
grep -a "\[cap\] captured\|\[cap\] node types" "$OUT/phi4_r11a$ATTEMPT.log" | head -5 >> "$OUT/session.log"
grep -a "^B-" "$OUT/phi4_r11a$ATTEMPT.log" >> "$OUT/session.log"
echo "R11-DONE $(date -u +%H:%M:%S)" >> "$OUT/session.log"
