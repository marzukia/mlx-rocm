#!/bin/bash
# P13.2b round 14 (the cloudy 22:37:53 re-rank + the t4110 audit gap
# finding): the serialized instrument on the PREFILL phase of phi4-mini,
# 2 runs, each with its own in-session reference arm (the standing
# control), the measured launch count per prefill step (the [cap]
# counter, the same wheel/session), the coverage line required inside
# 85-100% BEFORE any prefill partition is published. THE AUDIT GAP: the
# repo carries ZERO tracked prefill-side run output (p131/p133 exist as
# tools with no banked raws) - this session re-fires the unbanked p133
# shape work (the small-op classes at the prefill shapes, the same
# wheel/session class, the p13 venv) rather than reusing its numbers.
# THE HBM CONSTRAINT (the r14a1-a4 findings, named): <= 3 prefills per
# process; the CAP process (the warmup + the CAP prefill, the no-arena
# capture, the warm dcache, the steady-state count) and the REFINSTR
# process (the warmup + the REF + the INSTR, the in-session REF arm).
# NO SPEED SENTENCE (the standing instrument rule). The battery runs
# under the gpu.lock.1 hold (one GPU job at a time, the lane rule); 2
# runs x 2 processes + the p133 re-fire, sequential, one process each.
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p132b}
OUT=${OUT-$BASE/r14a$ATTEMPT}
PY=${PY-$HOME/.venvs/mlx-rocm-p13/bin/python}
TOOL=${TOOL-$HOME/llama.cpp/evidence/p13-1218/r14_probe.py}
P133=${P133-$HOME/llama.cpp/evidence/p13-1218/p133_prefillprobe.py}
MODEL=models/Phi-4-mini-instruct-q8full
PROMPT=$HOME/mlx-rocm/harness/battery/identity_prompt.txt
if [ "${DRY:-0}" = "1" ]; then
    echo "R14-DRY py=$PY tool=$TOOL out=$OUT (attempt $ATTEMPT)"
    md5sum "$TOOL" 2>/dev/null | awk '{print "R14-DRY tool_md5", $1}'
    md5sum "$P133" 2>/dev/null | awk '{print "R14-DRY p133_md5", $1}'
    md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" 2>/dev/null | awk '{print "R14-DRY wheel_so_md5", $1}'
    echo "R14-DRY arms (2 runs x 2 processes + the p133 re-fire, sequential, one process each): the CAP process (the warmup + the [cap] prefill) + the REFINSTR process (the warmup + the REF + the INSTR, the in-session REF arm); the p133 shape re-fire (the small-op classes at the prefill shapes)"
    echo "R14-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "R14-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT"
mkdir -p /tmp/p132b/r14a$ATTEMPT
echo "R14-START $(date -u +%H:%M:%S) attempt=$ATTEMPT" > "$OUT/session.log"
md5sum "$TOOL" | awk '{print "R14-TOOL-MD5 " $1}' >> "$OUT/session.log"
md5sum "$P133" | awk '{print "R14-P133-MD5 " $1}' >> "$OUT/session.log"
md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" | awk '{print "R14-WHEEL-SO-MD5 " $1}' >> "$OUT/session.log"
cd "$HOME"
exec 9>/home/andryo/gpu.lock.1
if ! flock -n 9; then
    echo "R14-ABORT gpu.lock.1 held by another job" >> "$OUT/session.log"
    exit 1
fi
# the p133 shape re-fire (the audit gap: the unbanked p133 work, re-fired
# on the same wheel/session class, the p13 venv)
LOG="$OUT/p133_refire.log"
timeout 300 "$PY" "$P133" > "$LOG" 2>&1
echo "R14-ARM p133-refire rc=$?" >> "$OUT/session.log"
grep -aE "^P133-|shape" "$LOG" | head -20 >> "$OUT/session.log"
for RUN in 1 2; do
    for MODE in CAP REFINSTR; do
        LOG="$OUT/phi4_r14a${ATTEMPT}_run${RUN}_${MODE}.log"
        R14ATT=$ATTEMPT MLX_PURE_DEBUG=1 timeout 300 "$PY" "$TOOL" "$MODEL" "$PROMPT" "$MODE" "$RUN" > "$LOG" 2>&1
        rc=$?
        echo "R14-ARM run$RUN-$MODE rc=$rc" >> "$OUT/session.log"
        grep -a "^B-\|^\[cap\]" "$LOG" | head -30 >> "$OUT/session.log"
    done
done
echo "R14-DONE $(date -u +%H:%M:%S)" >> "$OUT/session.log"
