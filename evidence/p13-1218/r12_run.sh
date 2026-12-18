#!/bin/bash
# P13.2b round 12 (the cloudy ROUND 11a3 ruling, the re-fired coverage run,
# ~4 min, one wheel, one session class, 25 processes - one arm per process,
# the standing instrument rule): the two r11a3 measurement defects fixed.
# (1) the KVSET 2:1 misattribution: the 64 __setitem__ calls = 128 write
# launches, counted ONCE (the dot: 64 SliceUpdate + 64 SliceUpdate Prod;
# the Prod = the producer node of the same writes, not an extra launch;
# no extra +64 on top of the 128); the call total published (516.9/step).
# (2) the floor correction invalid (the uniform 27.65 us/call subtraction
# has zero ranking power): the per-class quantities are MEASURED in
# dedicated per-class arms (one class at a time, the same wheel/session),
# not inferred from the total: the per-class WORK from the EXCLUDE arm
# (the class's launches skipped, the placeholder: C work = wall_ref -
# wall_noC, the direct measurement, no subtraction, no floor) and the
# per-class INSTRUMENT OVERHEAD from the PERCLASS arm's wall delta
# ((wall_C - wall_ref)/n_C, the serialization cost, varying per class).
# The pure overhead D from the DUMMY control (the no-op wrap, once per
# step, its own process). THE r12a2/a4/a5 DEFECTS (named): the first
# pre-drain used mx.eval on an already-evaluated array (a no-op - mx.eval
# waits for the array's dependencies, not the stream); mx.synchronize is
# the stream-level sync but does NOT wait for the enqueued work in this
# ROCm build (the sync-after-enqueue returns in ~70 us while the work
# takes 13 ms) - so the pre-drain is not possible mid-forward; the
# EXCLUDE wall is the work measurement instead.
# GATES (the pre-registration, the cloudy ROUND 12 order): the coverage in
# band (the launch_equiv vs the [cap], the 0.4% = the one 1024-slot
# expansion step, named) AND the corrected partition in band (the sum of
# the per-class EXCLUDE work vs the un-instrumented wall, 85-100%), else
# SHAPE-ONLY, no budget. NO SPEED SENTENCE (the standing instrument rule).
# The battery runs under the gpu.lock.1 hold (one GPU job at a time, the
# lane rule); 25 arms, sequential, one process each.
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p132b}
OUT=${OUT-$BASE/r12a$ATTEMPT}
PY=${PY-$HOME/.venvs/mlx-rocm-p13/bin/python}
TOOL=${TOOL-$HOME/llama.cpp/evidence/p13-1218/r12_probe.py}
MODEL=models/Phi-4-mini-instruct-q8full
PROMPT=$HOME/mlx-rocm/harness/battery/identity_prompt.txt
if [ "${DRY:-0}" = "1" ]; then
    echo "R12-DRY py=$PY tool=$TOOL out=$OUT (attempt $ATTEMPT)"
    md5sum "$TOOL" 2>/dev/null | awk '{print "R12-DRY tool_md5", $1}'
    md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" 2>/dev/null | awk '{print "R12-DRY wheel_so_md5", $1}'
    echo "R12-DRY arms (25, sequential, one process each): REF + PERCLASS x11 (GEMM LMHEAD_M LMHEAD_C ATTN ROPE RMSNORM ADD SWIGLU KVSET KVGET DEQUANT) + EXCLUDE x11 (the same set, the work-skipped class) + DUMMY + FULL"
    echo "R12-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "R12-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT"
mkdir -p /tmp/p132b/r12a$ATTEMPT
echo "R12-START $(date -u +%H:%M:%S) attempt=$ATTEMPT" > "$OUT/session.log"
md5sum "$TOOL" | awk '{print "R12-TOOL-MD5 " $1}' >> "$OUT/session.log"
md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" | awk '{print "R12-WHEEL-SO-MD5 " $1}' >> "$OUT/session.log"
cd "$HOME"
# the battery under the gpu.lock.1 hold (one GPU job at a time, the lane rule)
exec 9>/home/andryo/gpu.lock.1
if ! flock -n 9; then
    echo "R12-ABORT gpu.lock.1 held by another job" >> "$OUT/session.log"
    exit 1
fi
run_arm() {
    local ARM=$1 MODE=$2 CLS=${3-}
    local LOG="$OUT/phi4_r12a${ATTEMPT}_${ARM}.log"
    # MLX_PURE_DEBUG=1 = the [cap] print gate (the FULL arm's measured launch
    # counter; the r11 runner class - the r12a6 FULL defect named: the
    # flag missing, cap_nodes=None)
    MLX_PURE_DEBUG=1 timeout 300 "$PY" "$TOOL" "$MODEL" "$PROMPT" "$MODE" ${CLS} > "$LOG" 2>&1
    local rc=$?
    echo "R12-ARM $ARM rc=$rc" >> "$OUT/session.log"
    grep -a "^B-\|^\[cap\]" "$LOG" | head -40 >> "$OUT/session.log"
}
run_arm REF REF
for C in GEMM LMHEAD_M LMHEAD_C ATTN ROPE RMSNORM ADD SWIGLU KVSET KVGET DEQUANT; do
    run_arm "$C" PERCLASS "$C"
    run_arm "NO$C" EXCLUDE "$C"
done
run_arm DUMMY DUMMY
run_arm FULL FULL
echo "R12-DONE $(date -u +%H:%M:%S)" >> "$OUT/session.log"
