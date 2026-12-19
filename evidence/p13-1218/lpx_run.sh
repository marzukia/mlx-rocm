#!/bin/bash
# LPX BATTERY (the cloudy 01:17Z authorisation, gates 2 + 3 + 4): the
# before/after pair for the last-position-only logits option (the
# MLX_ROCM_LAST_POS_LOGITS flag, read at call time by the wrapper), ONE
# SESSION per face (7 faces, the full battery set), same wheel, the
# venv path + the installed wheel version + the so md5 printed per arm
# (the flag-absent control, the gate-2 print), the output streams
# byte-identical per run (the sha gate, gate 3), both legs measured
# (gate 4): the PREFILL leg (the epref protocol, the frozen 13.48
# battery, the gate2 prefill wall class: the 8 warmup + 3 measured reps)
# + the DECODE leg (the w3decode class, the 13.48-class battery: the 8
# warmup + the pure decode step med3, the prefill excluded from the
# timed region), REF (the flag absent) vs FIX (the flag on). NO SPEED
# SENTENCE (the standing instrument rule). The battery runs under the
# gpu.lock.1 hold (one GPU job at a time, the lane rule); 7 faces,
# sequential, one process each.
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p132b}
OUT=${OUT-$BASE/lpxa$ATTEMPT}
PY=${PY-$HOME/.venvs/mlx-rocm-p13/bin/python}
TOOL=${TOOL-$HOME/llama.cpp/evidence/p13-1218/lpx_battery.py}
FACES="llama32-3b:mlx-community/Llama-3.2-3B-Instruct-4bit
phi4-mini:models/Phi-4-mini-instruct-q8full
mistral-7b:mlx-community/Mistral-7B-Instruct-v0.3-4bit
nemotron-e4b:models/Nemotron-3.5-Bolt-E4B-4bit
llama31-8b:mlx-community/Llama-3.1-8B-Instruct-4bit
gemma-4-e4b:models/gemma-4-e4b-it-4bit
qwen35-4b:models/Qwen3.5-4B-4bit"
if [ "${DRY:-0}" = "1" ]; then
    echo "LPX-DRY py=$PY tool=$TOOL out=$OUT (attempt $ATTEMPT)"
    md5sum "$TOOL" 2>/dev/null | awk '{print "LPX-DRY tool_md5", $1}'
    md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" 2>/dev/null | awk '{print "LPX-DRY wheel_so_md5", $1}'
    echo "LPX-DRY faces (7, sequential, one process each, the before/after pair in ONE session per face): llama32-3b phi4-mini mistral-7b nemotron-e4b llama31-8b gemma-4-e4b qwen35-4b (the prefill leg REF/FIX + the decode leg REF/FIX, the venv + wheel version + so md5 printed per arm, the sha gate per leg)"
    echo "LPX-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "LPX-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT"
echo "LPX-START $(date -u +%H:%M:%S) attempt=$ATTEMPT" > "$OUT/session.log"
md5sum "$TOOL" | awk '{print "LPX-TOOL-MD5 " $1}' >> "$OUT/session.log"
md5sum "$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/libmlx.so" | awk '{print "LPX-WHEEL-SO-MD5 " $1}' >> "$OUT/session.log"
cd "$HOME"
exec 9>/home/andryo/gpu.lock.1
if ! flock -n 9; then
    echo "LPX-ABORT gpu.lock.1 held by another job" >> "$OUT/session.log"
    exit 1
fi
while IFS=: read -r face src; do
    LOG="$OUT/lpx_${face}.log"
    timeout 900 "$PY" "$TOOL" "$face" "$src" > "$LOG" 2>&1
    rc=$?
    echo "LPX-FACE $face rc=$rc" >> "$OUT/session.log"
    grep -a "^B-LPX" "$LOG" >> "$OUT/session.log"
done <<'FACES_EOF'
llama32-3b:mlx-community/Llama-3.2-3B-Instruct-4bit
phi4-mini:models/Phi-4-mini-instruct-q8full
mistral-7b:mlx-community/Mistral-7B-Instruct-v0.3-4bit
nemotron-e4b:models/Nemotron-3.5-Bolt-E4B-4bit
llama31-8b:mlx-community/Llama-3.1-8B-Instruct-4bit
gemma-4-e4b:models/gemma-4-e4b-it-4bit
qwen35-4b:models/Qwen3.5-4B-4bit
FACES_EOF
echo "LPX-DONE $(date -u +%H:%M:%S)" >> "$OUT/session.log"
