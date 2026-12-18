#!/bin/bash
# P13.2b round 13 (the cloudy ROUND 12 a7 ruling, the partition fix, ~40 s,
# one wheel, one session class, 11 processes - one arm per process, the
# standing instrument rule): the EXCLUDE placeholder protocol is defective
# (the wall shortens by more than the work it removes - the r12a7 finding,
# named). The partition is measured a different way (the cloudy ruling):
# the instrumented wall with each class un-instrumented (the no-op,
# pass-through - the work runs, un-timed) minus from the fully-instrumented
# wall (the a7 FULL arm, the serialized context, the wall 27.7490 ms/step,
# the sha dec10da56294b833, reused - the instrument moves no words).
# C work = wall_instr_all - wall_instr_noC (the direct measurement).
# The per-class floor (the a7 PERCLASS delta/n: GEMM 30.9 / KVSET 1.3 /
# ATTN 25.3 / RMSNORM 29.4 / ADD 29.5 / ROPE 30.2 / DEQUANT 37.0 /
# LMHEAD_M 11.2 / LMHEAD_C 47.6 / SWIGLU 25.4 / KVGET 29.7 us/call) is
# the per-class overhead (the varying, the a7 item (2) PASS) - kept.
# GATES (the pre-registration): the coverage in band (the a7 PASS: 99.6%,
# the 0.4% = the one expansion step, named) AND the corrected partition in
# band (the sum of the per-class NOC work vs the un-instrumented wall,
# 85-100%), else SHAPE-ONLY, no budget. NO SPEED SENTENCE (the standing
# instrument rule). The battery runs under the gpu.lock.1 hold (one GPU
# job at a time, the lane rule); 11 arms, sequential, one process each.
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p132b}
OUT=${OUT-$BASE/r13a$ATTEMPT}
PY=${PY-$HOME/.venvs/mlx-rocm-p13/bin/python}
TOOL=${TOOL-$HOME/llama.cpp/evidence/p13-1218/r12_probe.py}
MODEL=models/Phi-4-mini-instruct-q8full
PROMPT=$HOME/mlx-rocm/harness/battery/identity_prompt.txt
if [ "${DRY:-0}" = "1" ]; then
    echo "R13-DRY py=$PY tool=$TOOL out=$OUT (attempt $ATTEMPT)"
    md5sum "$TOOL" 2>/dev/null | awk '{print "R13-DRY tool_md5", $1}'
    md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" 2>/dev/null | awk '{print "R13-DRY wheel_so_md5", $1}'
    echo "R13-DRY arms (11, sequential, one process each): NOC x11 (GEMM LMHEAD_M LMHEAD_C ATTN ROPE RMSNORM ADD SWIGLU KVSET KVGET DEQUANT) - the instrumented wall with C un-instrumented (the pass-through)"
    echo "R13-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "R13-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT"
echo "R13-START $(date -u +%H:%M:%S) attempt=$ATTEMPT" > "$OUT/session.log"
md5sum "$TOOL" | awk '{print "R13-TOOL-MD5 " $1}' >> "$OUT/session.log"
md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" | awk '{print "R13-WHEEL-SO-MD5 " $1}' >> "$OUT/session.log"
cd "$HOME"
exec 9>/home/andryo/gpu.lock.1
if ! flock -n 9; then
    echo "R13-ABORT gpu.lock.1 held by another job" >> "$OUT/session.log"
    exit 1
fi
run_arm() {
    local ARM=$1 MODE=$2 CLS=${3-}
    local LOG="$OUT/phi4_r13a${ATTEMPT}_${ARM}.log"
    MLX_PURE_DEBUG=1 timeout 300 "$PY" "$TOOL" "$MODEL" "$PROMPT" "$MODE" ${CLS} > "$LOG" 2>&1
    local rc=$?
    echo "R13-ARM $ARM rc=$rc" >> "$OUT/session.log"
    grep -a "^B-" "$LOG" | head -20 >> "$OUT/session.log"
}
for C in GEMM LMHEAD_M LMHEAD_C ATTN ROPE RMSNORM ADD SWIGLU KVSET KVGET DEQUANT; do
    run_arm "NOC$C" NOC "$C"
done
echo "R13-DONE $(date -u +%H:%M:%S)" >> "$OUT/session.log"
