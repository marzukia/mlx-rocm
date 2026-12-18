#!/bin/bash
# LEG RE-RANK (op 22:0xZ, via cloudy): the in-band prefill wall re-run, the
# frozen 13.48 battery (the so 7d405d81, the wheel f961986, the p13 venv),
# the gate2 prefill wall class (the warmup 8 unmeasured + the 3 measured
# replications of identity_run(gen=1)), one face per process, serial (the
# ebar class), the gpu.lock.1 hold. THE 4 PREFERRED faces (llama32,
# mistral, nemotron, phi4-mini) + llama31 (the 2416/2516 stability check,
# 3 clean replications, the known pin row, the determinism item stays
# open). THE SCORED METRIC: the prefill wall (the prompt process time) -
# the 80% min across prefill target. NO SPEED SENTENCE (the standing
# instrument rule).
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/epref}
OUT=${OUT-$BASE/a$ATTEMPT}
PY=${PY-$HOME/.venvs/mlx-rocm-p13/bin/python}
TOOL=${TOOL-$HOME/llama.cpp/evidence/p13-1218/epref_driver.py}
if [ "${DRY:-0}" = "1" ]; then
    echo "EPREF-DRY py=$PY tool=$TOOL out=$OUT (attempt $ATTEMPT)"
    md5sum "$TOOL" 2>/dev/null | awk '{print "EPREF-DRY tool_md5", $1}'
    md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" 2>/dev/null | awk '{print "EPREF-DRY wheel_so_md5", $1}'
    echo "EPREF-DRY faces (5, sequential, one process each): llama32-3b mistral-7b nemotron-e4b phi4-mini llama31-8b"
    echo "EPREF-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "EPREF-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT"
echo "EPREF-START $(date -u +%H:%M:%S) attempt=$ATTEMPT" > "$OUT/session.log"
md5sum "$TOOL" | awk '{print "EPREF-TOOL-MD5 " $1}' >> "$OUT/session.log"
md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" | awk '{print "EPREF-WHEEL-SO-MD5 " $1}' >> "$OUT/session.log"
cd "$HOME"
exec 9>/home/andryo/gpu.lock.1
if ! flock -n 9; then
    echo "EPREF-ABORT gpu.lock.1 held by another job" >> "$OUT/session.log"
    exit 1
fi
FACES="llama32-3b:mlx-community/Llama-3.2-3B-Instruct-4bit
mistral-7b:mlx-community/Mistral-7B-Instruct-v0.3-4bit
nemotron-e4b:models/Nemotron-3.5-Bolt-E4B-4bit
phi4-mini:models/Phi-4-mini-instruct-q8full
llama31-8b:mlx-community/Llama-3.1-8B-Instruct-4bit"
echo "$FACES" | while IFS=: read -r id src; do
    echo "EPREF-RUN $id $(date -u +%H:%M:%S)" >> "$OUT/session.log"
    timeout 900 "$PY" "$TOOL" "$id" "$src" > "$OUT/epref_${id}.log" 2>&1
    echo "EPREF-ARM $id rc=$?" >> "$OUT/session.log"
    grep -a "^B-EPREF" "$OUT/epref_${id}.log" >> "$OUT/session.log"
done
echo "EPREF-DONE $(date -u +%H:%M:%S)" >> "$OUT/session.log"
