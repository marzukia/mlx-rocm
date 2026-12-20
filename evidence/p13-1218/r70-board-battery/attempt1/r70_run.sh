#!/bin/bash
set -u
ATTEMPT="$HOME/${R70_ATTEMPT_DIR:-r70-attempt1}"
WORK="${R70_WORK:-$HOME/r47-onewheel-worktree}"
VENV="${R70_VENV:-$HOME/r62-attempt1/venv}"
UV="${R70_UV:-$HOME/.local/bin/uv}"
PROBE="${R70_PROBE:-$ATTEMPT/r70_probe.py}"
EXPECTED_HEAD="${R70_EXPECTED_HEAD:-3aa55be61e5a5eb5b2c08b19f7cade436f492d23}"
CAP_S="${R70_CAP_S:-720}"
FACE_TIMEOUT="${R70_FACE_TIMEOUT:-90}"
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
ulimit -c 0
mkdir -p "$ATTEMPT"
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then
    printf '%s\n' 'R70-ABORT gpu.lock.1 held by another job' | tee -a "$ATTEMPT/session.log"
    exit 3
fi
log() { printf '%s\n' "$*" | tee -a "$ATTEMPT/session.log"; }
log "R70-SESSION-START $(date -u +%Y-%m-%dT%H:%M:%SZ)"
log "R70-CAP ${CAP_S}s overall; ${FACE_TIMEOUT}s per face process"
if test -n "$(git -C "$WORK" status --porcelain)"; then
    log 'R70-ABORT worktree not clean'
    exit 4
fi
if test "$(git -C "$WORK" rev-parse HEAD)" != "$EXPECTED_HEAD"; then
    log 'R70-ABORT current-tree head mismatch'
    exit 5
fi
start_epoch=$(date +%s)
log "R70-BUILD-START $(date -u +%Y-%m-%dT%H:%M:%SZ) head=$EXPECTED_HEAD"
(
    cd "$WORK" || exit 1
    CMAKE_ARGS='-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DMLX_BUILD_PYTHON_BINDINGS=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm' timeout 120s "$UV" pip install --python "$VENV/bin/python" --no-deps --reinstall --no-cache "$WORK"
) >"$ATTEMPT/current-tree-build.log" 2>&1
build_rc=$?
log "R70-BUILD-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$build_rc"
if test "$build_rc" -ne 0; then
    exit "$build_rc"
fi
so="$VENV/lib/python3.14/site-packages/mlx/lib/libmlx.so"
wheel_md5=$(md5sum "$so" | awk '{print $1}')
printf '%s\n' "$wheel_md5" >"$ATTEMPT/current-tree.so.md5"
log "R70-WHEEL-MD5 $wheel_md5"
run_face() {
    face=$1
    model=$2
    process=$3
    elapsed=$(( $(date +%s) - start_epoch ))
    remaining=$(( CAP_S - elapsed ))
    if test "$remaining" -le 0; then
        log "R70-CAP-STOP face=$face process=$process elapsed_s=$elapsed"
        return 124
    fi
    timeout_s=$remaining
    if test "$timeout_s" -gt "$FACE_TIMEOUT"; then timeout_s=$FACE_TIMEOUT; fi
    out="$ATTEMPT/$face-process$process-raw"
    mkdir -p "$out"
    log "R70-ARM-START face=$face process=$process timeout_s=$timeout_s repo_head=$EXPECTED_HEAD wheel_md5=$wheel_md5"
    (
        cd "$WORK" || exit 1
        R70_REPO="$WORK" R70_EXPECTED_SO_MD5="$wheel_md5" R70_BINARY_SOURCE="R70_CURRENT_TREE_${EXPECTED_HEAD:0:7}" R70_REQUIRE_RESIDENCY=0 R70_REPS=10 R70_OUTPUT_GATE=0 "$VENV/bin/python" "$PROBE" "$face" "$model" "$out" unprofiled
    ) >"$ATTEMPT/$face-process$process-run.log" 2>&1
    rc=$?
    printf '%s\n' "$rc" >"$ATTEMPT/$face-process$process-run.rc"
    log "R70-ARM-DONE face=$face process=$process rc=$rc"
    return 0
}
run_face llama32-3b "$HOME/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e" 1
run_face llama32-3b "$HOME/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e" 2
run_face phi4-mini "$HOME/models/Phi-4-mini-instruct-q8full" 1
run_face phi4-mini "$HOME/models/Phi-4-mini-instruct-q8full" 2
run_face mistral-7b "$HOME/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5" 1
run_face mistral-7b "$HOME/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5" 2
run_face llama31-8b "$HOME/.cache/huggingface/hub/models--mlx-community--Llama-3.1-8B-Instruct-4bit/snapshots/90215b22ec18e72f623dde2ea7af4097025160e2" 1
run_face llama31-8b "$HOME/.cache/huggingface/hub/models--mlx-community--Llama-3.1-8B-Instruct-4bit/snapshots/90215b22ec18e72f623dde2ea7af4097025160e2" 2
run_face gemma-4-e4b "$HOME/models/gemma-4-e4b-it-4bit" 1
run_face gemma-4-e4b "$HOME/models/gemma-4-e4b-it-4bit" 2
run_face qwen35-4b "$HOME/.cache/huggingface/hub/models--mlx-community--Qwen3.5-4B-4bit/snapshots/0e7ffd5c629ef7719d4cbc04069232580bfa9d9c" 1
run_face qwen35-4b "$HOME/.cache/huggingface/hub/models--mlx-community--Qwen3.5-4B-4bit/snapshots/0e7ffd5c629ef7719d4cbc04069232580bfa9d9c" 2
run_face nemotron-e4b "$HOME/models/Nemotron-3.5-Bolt-E4B-4bit" 1
run_face nemotron-e4b "$HOME/models/Nemotron-3.5-Bolt-E4B-4bit" 2
log "R70-SESSION-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) elapsed_s=$(( $(date +%s) - start_epoch ))"
exit 0
