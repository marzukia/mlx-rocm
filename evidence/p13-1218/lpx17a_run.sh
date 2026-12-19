#!/bin/bash
# ROUND 17A (the cloudy ROUND 16 ruling, ORDER ROUND 17): the clean
# phi4-mini pair, one arm per process, REF FIRST in a fresh process. BOTH
# arms print: the venv + wheel version + so md5 + tool md5 + flag file
# md5; the allocator state before the model call (rocm-smi VRAM; the
# dcache peak from the wheel's exit stats line); the logits allocation
# bytes (the cloudy memory finding: ~783 MB unfixed vs ~0.8 MB fixed);
# the export_to_dot histogram BEFORE mx.eval (the ROUND 16 defect fix);
# the prefill med3 + the decode med3; the stream sha + rc per arm.
# PRE-REGISTERED READS: REF lands and FIX within 3 ms = the 90 ms
# attribution confirmed dead, the prefill target moves to the
# matrix+attention class; FIX drops >= 20 ms = the 43% story lives and
# the lpxa1 pair was wrong. NO speed sentence beyond the paired deltas;
# NO PR, NO battery, NO mistral re-run until the cloudy ruling.
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p132b}
OUT=${OUT-$BASE/lpx17a$ATTEMPT}
PY=${PY-$HOME/.venvs/mlx-rocm-p13/bin/python}
TOOL=${TOOL-$HOME/llama.cpp/evidence/p13-1218/lpx17a.py}
if [ "${DRY:-0}" = "1" ]; then
    echo "L17A-DRY py=$PY tool=$TOOL out=$OUT (attempt $ATTEMPT)"
    md5sum "$TOOL" 2>/dev/null | awk '{print "L17A-DRY tool_md5", $1}'
    md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" 2>/dev/null | awk '{print "L17A-DRY wheel_so_md5", $1}'
    echo "L17A-DRY arms (2, sequential, one process each, REF first): phi4-mini REF, phi4-mini FIX"
    echo "L17A-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "L17A-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT"
echo "L17A-START $(date -u +%H:%M:%S) attempt=$ATTEMPT" > "$OUT/session.log"
md5sum "$TOOL" | awk '{print "L17A-TOOL-MD5 " $1}' >> "$OUT/session.log"
md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" | awk '{print "L17A-WHEEL-SO-MD5 " $1}' >> "$OUT/session.log"
md5sum "$HOME/mlx-rocm/harness/f32_logits.py" | awk '{print "L17A-FLAGFILE-MD5 " $1}' >> "$OUT/session.log"
cd "$HOME"
exec 9>/home/andryo/gpu.lock.1
if ! flock -n 9; then
    echo "L17A-ABORT gpu.lock.1 held by another job" >> "$OUT/session.log"
    exit 1
fi
for ARM in REF FIX; do
    LOG="$OUT/lpx17a_phi4-mini_${ARM}.log"
    timeout 600 "$PY" "$TOOL" phi4-mini models/Phi-4-mini-instruct-q8full "$ARM" "$OUT/prefill_phi4-mini_${ARM}.dot" > "$LOG" 2>&1
    rc=$?
    echo "L17A-ARM $ARM rc=$rc" >> "$OUT/session.log"
    grep -a "^B-L17A" "$LOG" >> "$OUT/session.log"
done
echo "L17A-DONE $(date -u +%H:%M:%S)" >> "$OUT/session.log"
