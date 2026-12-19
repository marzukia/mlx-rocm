#!/bin/bash
# ROUND 18A (the cloudy ROUND 17 ruling, ORDER ROUND 18 item 18A): the
# paired design on phi4-mini - ONE process, the model loaded ONCE, 10
# REF/FIX pairs with the first-in-pair alternating, PREFILL only. PER REP
# print: the flag value read, the returned shape, the wall, the allocator
# active bytes (rocm-smi GPU[0] used), the first-token stream sha. If a
# REF rep dies, record the rep index and the requested bytes (the
# capability finding, not a defect). PUBLISH: the per-pair delta as
# median + mean with the SURVIVING PAIR COUNT. PRE-REGISTERED READS:
# paired median |delta| <= 1 ms = prefill-NEUTRAL (a memory/capability
# deliverable, the speed target moves to the matrix + attention class);
# FIX faster by >= 15 ms = the shape reduction carries most of the row;
# 1-15 ms = a trade the cloudy decides. NO speed sentence beyond the
# paired deltas; NO PR, NO battery, NO mistral re-run until the cloudy
# ruling. The battery runs under the gpu.lock.1 hold.
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p132b}
OUT=${OUT-$BASE/lpx18a$ATTEMPT}
PY=${PY-$HOME/.venvs/mlx-rocm-p13/bin/python}
TOOL=${TOOL-$HOME/llama.cpp/evidence/p13-1218/lpx18a.py}
PAIRS=${PAIRS-10}
if [ "${DRY:-0}" = "1" ]; then
    echo "L18A-DRY py=$PY tool=$TOOL out=$OUT pairs=$PAIRS (attempt $ATTEMPT)"
    md5sum "$TOOL" 2>/dev/null | awk '{print "L18A-DRY tool_md5", $1}'
    md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" 2>/dev/null | awk '{print "L18A-DRY wheel_so_md5", $1}'
    echo "L18A-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "L18A-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT"
echo "L18A-START $(date -u +%H:%M:%S) attempt=$ATTEMPT pairs=$PAIRS" > "$OUT/session.log"
md5sum "$TOOL" | awk '{print "L18A-TOOL-MD5 " $1}' >> "$OUT/session.log"
md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" | awk '{print "L18A-WHEEL-SO-MD5 " $1}' >> "$OUT/session.log"
md5sum "$HOME/mlx-rocm/harness/f32_logits.py" | awk '{print "L18A-FLAGFILE-MD5 " $1}' >> "$OUT/session.log"
cd "$HOME"
exec 9>/home/andryo/gpu.lock.1
if ! flock -n 9; then
    echo "L18A-ABORT gpu.lock.1 held by another job" >> "$OUT/session.log"
    exit 1
fi
LOG="$OUT/lpx18a_phi4-mini.log"
timeout 900 "$PY" "$TOOL" phi4-mini models/Phi-4-mini-instruct-q8full "$PAIRS" > "$LOG" 2>&1
rc=$?
echo "L18A-ARM rc=$rc" >> "$OUT/session.log"
grep -a "^B-L18A" "$LOG" >> "$OUT/session.log"
echo "L18A-DONE $(date -u +%H:%M:%S) rc=$rc" >> "$OUT/session.log"
