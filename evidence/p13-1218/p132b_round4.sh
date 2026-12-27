#!/bin/bash
# P13.2b round 4 (cloudy ruling 17:18Z, bounded: ONE code read + ONE run,
# then it stops at him): the C shape (both arms: the arena armed after the
# prefill + the capture), phi4, 10 steps, ~50 s of card. The read named the
# spin site: the HipEvent::wait() spin loop (event.hip, the default
# non-blocking path) - the record eval's Synchronizer event is recorded on
# the capturing stream (deferred to graph execution), so hipEventQuery never
# returns hipSuccess while the capture is open. The [evwait] prints (the
# entry line with the g_decode_capturing state, the spin-start line, the
# periodic probe) bracket the spin BY NAME. The [sync] S1-S6 prints (the
# exception-handler stream-flush path, the B-shape evidence) + the per-step
# high_water + the overflowed flag ride too. THE GATE (pre-registered): the
# arm log MUST contain [evwait] or [sync] lines; zero = the run does not
# count and no outcome may be reported. The instrument fix (standing from
# tonight): every instrument line carries HH:MM:SS.mmm, both streams, the
# tool flushes stdout at each print. One dir per attempt (r4a1).
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p132b}
OUT=${OUT-$BASE/r4a$ATTEMPT}
PY=${PY-$HOME/.venvs/mlx-rocm-p13/bin/python}
TOOL=${TOOL-$HOME/llama.cpp/evidence/p13-1218/p132b_diag.py}
MODEL=models/Phi-4-mini-instruct-q8full
PROMPT=$HOME/mlx-rocm/harness/battery/identity_prompt.txt
if [ "${DRY:-0}" = "1" ]; then
    echo "P132B-R4-DRY py=$PY"
    echo "P132B-R4-DRY tool=$TOOL"
    echo "P132B-R4-DRY out=$OUT (attempt $ATTEMPT)"
    md5sum "$TOOL" 2>/dev/null | awk '{print "P132B-R4-DRY tool_md5", $1}'
    md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" 2>/dev/null | awk '{print "P132B-R4-DRY wheel_so_md5", $1}'
    echo "P132B-R4-DRY arm: both (the C shape), MLX_PURE_DEBUG=1, phi4, 10 steps, timeout 150"
    echo "P132B-R4-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "P132B-R4-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT"
echo "P132B-R4-START $(date -u +%H:%M:%S) attempt=$ATTEMPT" > "$OUT/session.log"
md5sum "$TOOL" | awk '{print "P132B-R4-TOOL-MD5 " $1}' >> "$OUT/session.log"
md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" | awk '{print "P132B-R4-WHEEL-SO-MD5 " $1}' >> "$OUT/session.log"
MLX_PURE_DEBUG=1 timeout 150 "$PY" "$TOOL" "$MODEL" "$PROMPT" "both" 10 > "$OUT/both_result.log" 2>&1
rc=$?
echo "P132B-R4-ARM both rc=$rc (124 = the timeout = the spin; the [evwait] lines = the spin bracketed by name)" >> "$OUT/session.log"
evwait=$(grep -ac "\[evwait\]" "$OUT/both_result.log")
syncs=$(grep -ac "\[sync\]" "$OUT/both_result.log")
echo "P132B-R4-GATE evwait_lines=$evwait sync_lines=$syncs (zero of both = the run does not count, no outcome reported)" >> "$OUT/session.log"
grep -a "^B-\|^\[sync\]\|^\[evwait\]" "$OUT/both_result.log" >> "$OUT/session.log"
echo "P132B-R4-DONE $(date -u +%H:%M:%S)" >> "$OUT/session.log"
