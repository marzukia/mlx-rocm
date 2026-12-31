#!/bin/bash
# R4946 seven-face decode battery: serial one-process-per-face, hard 720 s
# stop. The frozen-pin regime env (trace + fused staging + dequant cache
# cap) is inherited; the battery pops the cache var itself (the
# default-pin leg). The battery tool is a scratch copy (shim) so the
# build tree stays clean: only the EXPECTED_SO_MD5 pin line differs.
set -u
ATTEMPT=${ATTEMPT-1}
export ATTEMPT
BASE=/var/tmp/r4948
OUT=${OUT-$BASE/battery-a$ATTEMPT}
REPO=/var/tmp/r4948-$ARM
PY=/home/andryo/.venvs/mlx-rocm-r4948-$ARM/bin/python
TOOL=$BASE/tool-$ARM/evidence/p13-1218/decode_battery.py
TREE_TOOL=$REPO/evidence/p13-1218/decode_battery.py
FINALIZE=$REPO/evidence/p13-1218/decode_battery_finalize.py
SO=/home/andryo/.venvs/mlx-rocm-r4948-$ARM/lib/python3.14/site-packages/mlx/lib/libmlx.so
PROMPT=$BASE/tool-$ARM/harness/battery/identity_prompt.txt
EXPECTED_SO=$EXPECTED_SO_MD5
PER_FACE_BOUND=120
SESSION_BOUND=720
TMPDIR=${R4948_TMPDIR-$BASE/tmp}
export TMPDIR
FACES="llama32-3b:/home/andryo/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e
phi4-mini:$HOME/models/Phi-4-mini-instruct-q8full
mistral-7b:/home/andryo/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5
llama31-8b:/home/andryo/.cache/huggingface/hub/models--mlx-community--Llama-3.1-8B-Instruct-4bit/snapshots/90215b22ec18e72f623dde2ea7af4097025160e2
gemma-4-e4b:$HOME/models/gemma-4-e4b-it-4bit
qwen35-4b:$HOME/models/Qwen3.5-4B-4bit
nemotron-e4b:$HOME/models/Nemotron-3.5-Bolt-E4B-4bit"
if [ -z "${BOX_NAME:-}" ]; then echo "DECODE-ABORT BOX_NAME must come from the environment"; exit 1; fi
export BOX_NAME
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then echo "DECODE-ABORT $OUT exists and is non-empty"; exit 1; fi
mkdir -p "$OUT/raw" "$TMPDIR"
SESSION_RAW=$OUT/raw/session.log
echo "DECODE-START $(date -u +%H:%M:%S) attempt=$ATTEMPT arm=$ARM faces=7 reps=10 per_face_bound=$PER_FACE_BOUND session_bound=$SESSION_BOUND regime=frozen-pin" > "$SESSION_RAW"
{
    echo "DECODE-TOOL-MD5 $(md5sum "$TOOL" | awk '{print $1}')"
    echo "DECODE-TREE-TOOL-MD5 $(md5sum "$TREE_TOOL" | awk '{print $1}')"
    echo "DECODE-FINALIZE-MD5 $(md5sum "$FINALIZE" | awk '{print $1}')"
    echo "DECODE-WHEEL-SO-MD5 $(md5sum "$SO" | awk '{print $1}')"
    echo "DECODE-PROMPT-MD5 $(md5sum "$PROMPT" | awk '{print $1}')"
    echo "DECODE-TREE-HEAD $(git -C "$REPO" rev-parse HEAD)"
    echo "DECODE-CONFIG pin=default overrides=regime-frozen-pin churn_state_label=1 tmpdir=$TMPDIR box_name_source=environment"
} >> "$SESSION_RAW"
if [ "$(md5sum "$SO" | awk '{print $1}')" != "$EXPECTED_SO" ]; then echo "DECODE-ABORT wheel md5 mismatch" >> "$SESSION_RAW"; exit 1; fi
cd "$REPO" || exit 1
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then echo "DECODE-ABORT gpu.lock.1 held by another job" >> "$SESSION_RAW"; exit 1; fi
LOCKED=1
cleanup() { if [ "${LOCKED:-0}" = "1" ]; then flock -u 9; LOCKED=0; fi; }
trap cleanup EXIT
start_epoch=$(date +%s)
run_rc=0
while IFS=: read -r face src; do
    now=$(date +%s)
    elapsed=$((now-start_epoch))
    if [ "$elapsed" -ge $((SESSION_BOUND-20)) ]; then
        echo "DECODE-SESSION-STOP face=$face reason=session_bound elapsed_s=$elapsed" >> "$SESSION_RAW"
        run_rc=1
        break
    fi
    bound=$PER_FACE_BOUND
    remaining=$((SESSION_BOUND-elapsed))
    if [ "$remaining" -lt "$bound" ]; then bound=$remaining; fi
    if [ "$bound" -lt 1 ]; then run_rc=1; break; fi
    echo "DECODE-FACE-START $(date -u +%H:%M:%S) face=$face bound=$bound" >> "$SESSION_RAW"
    face_start=$(date +%s)
    env -u MLX_ROCM_DEQUANT_F32_PIN TMPDIR="$TMPDIR" DB_REPS=10 DB_CHURN_STATE_LABEL=1 timeout "$bound" "$PY" "$TOOL" "$face" "$src" "$OUT/raw" > "$OUT/raw/$face.log" 2>&1
    face_rc=$?
    echo "DECODE-FACE-DONE $(date -u +%H:%M:%S) face=$face rc=$face_rc elapsed_s=$(( $(date +%s)-face_start ))" >> "$SESSION_RAW"
    grep -a '^B-DECODE' "$OUT/raw/$face.log" >> "$SESSION_RAW" || true
    if [ "$face_rc" -ne 0 ]; then run_rc=1; fi
done <<FACES_EOF
$FACES
FACES_EOF
echo "DECODE-FACES-DONE $(date -u +%H:%M:%S) rc=$run_rc" >> "$SESSION_RAW"
python3 "$FINALIZE" "$OUT" "$HOME" "$BOX_NAME" "$TOOL" "$SO" "$PROMPT" "$run_rc" > "$OUT/raw/finalize.log" 2>&1
finalize_rc=$?
echo "DECODE-FINALIZE rc=$finalize_rc" >> "$SESSION_RAW"
if [ "$finalize_rc" -ne 0 ]; then run_rc=1; fi
if [ ! -s "$OUT/terminal.md" ]; then printf '# SEVEN-FACE DECODE BATTERY terminal\n\nRun failed rc=%d; see session.log and raw logs. No board read published.\n' "$run_rc" > "$OUT/terminal.md"; fi
echo "DECODE-DONE $(date -u +%H:%M:%S) rc=$run_rc" >> "$SESSION_RAW"
cleanup
trap - EXIT
exit "$run_rc"
