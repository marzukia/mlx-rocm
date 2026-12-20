#!/bin/bash
set -u
W="$HOME/r73b-board-6312ad6"
V="$HOME/r62-attempt1/venv"
A="$HOME/r73b-attempt1"
UV="$HOME/.local/bin/uv"
PROBE="$A/r70_probe.py"
EXPECTED_HEAD=6312ad6caa61cd0ac3103a50b44f91c49a9c48e5
EXPECTED_VERSION=0.32.3.dev20261219+6312ad6c
EXPECTED_MD5=7f741814096164ab1883328c11882965
CAP_S=720
FACE_TIMEOUT=90
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
ulimit -c 0
mkdir -p "$A"
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then
    printf '%s\n' 'R73B-ABORT gpu.lock.1 held by another job' | tee -a "$A/session.log"
    exit 3
fi
log() { printf '%s\n' "$*" | tee -a "$A/session.log"; }
start_epoch=$(date +%s)
log "R70-SESSION-START $(date -u +%Y-%m-%dT%H:%M:%SZ)"
log "R73B-ORDER Cloudy R73b cap=${CAP_S}s overall; ${FACE_TIMEOUT}s per face process"
log "R73B-WORK $W expected_head=$EXPECTED_HEAD"
if test -n "$(git -C "$W" status --porcelain)"; then
    log 'R73B-ABORT detached worktree not clean'
    exit 4
fi
actual_head=$(git -C "$W" rev-parse HEAD)
if test "$actual_head" != "$EXPECTED_HEAD"; then
    log "R73B-ABORT detached head mismatch actual=$actual_head"
    exit 5
fi
board_so="$HOME/r63-attempt4/board-mlx/lib/libmlx.so"
if test ! -f "$board_so"; then
    log "R73B-ABORT board package missing $board_so"
    exit 6
fi
board_md5=$(md5sum "$board_so" | awk '{print $1}')
if test "$board_md5" != "$EXPECTED_MD5"; then
    log "R73B-ABORT board md5=$board_md5"
    exit 7
fi
remaining=$(( CAP_S - ( $(date +%s) - start_epoch ) ))
if test "$remaining" -le 0; then
    log 'R70-CAP-STOP before build'
    exit 124
fi
build_timeout=$remaining
if test "$build_timeout" -gt 180; then build_timeout=180; fi
log "R73B-BUILD-START $(date -u +%Y-%m-%dT%H:%M:%SZ) head=$EXPECTED_HEAD expected_version=$EXPECTED_VERSION timeout_s=$build_timeout"
(
    cd "$W" || exit 1
    CMAKE_ARGS='-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DMLX_BUILD_PYTHON_BINDINGS=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm' timeout "${build_timeout}s" "$UV" pip install --python "$V/bin/python" --no-deps --reinstall --no-cache "$W"
) >"$A/candidate-build.log" 2>&1
build_rc=$?
log "R73B-BUILD-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$build_rc"
if test "$build_rc" -ne 0; then exit "$build_rc"; fi
so="$V/lib/python3.14/site-packages/mlx/lib/libmlx.so"
if ! version=$("$V/bin/python" -c 'import importlib.metadata; print(importlib.metadata.version("mlx"))'); then
    log 'R73B-ABORT cannot read installed wheel version'
    exit 9
fi
wheel_md5=$(md5sum "$so" | awk '{print $1}')
printf '%s\n' "$version" >"$A/wheel.version"
printf '%s\n' "$wheel_md5" >"$A/wheel.so.md5"
log "R73B-WHEEL-VERSION $version"
log "R73B-WHEEL-MD5 $wheel_md5"
if test "$version" = "$EXPECTED_VERSION" && test "$wheel_md5" != "$EXPECTED_MD5"; then
    log "R73B-ABORT genuine unexplained residue version=$version md5=$wheel_md5"
    exit 8
fi
if test "$version" = "$EXPECTED_VERSION" && test "$wheel_md5" = "$EXPECTED_MD5"; then
    binary_class=BOARD_IDENTICAL
else
    binary_class=BOARD_SOURCE_EQUIVALENT
fi
log "R73B-BINARY-CLASS $binary_class"
run_face() {
    face=$1
    model=$2
    process=$3
    elapsed=$(( $(date +%s) - start_epoch ))
    remaining=$(( CAP_S - elapsed ))
    if test "$remaining" -le 0; then
        log "R70-CAP-STOP face=$face process=$process elapsed_s=$elapsed"
        log "R70-SESSION-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) cap_stop=1"
        exit 124
    fi
    timeout_s=$remaining
    if test "$timeout_s" -gt "$FACE_TIMEOUT"; then timeout_s=$FACE_TIMEOUT; fi
    out="$A/$face-process$process-raw"
    mkdir -p "$out"
    log "R70-ARM-START face=$face process=$process timeout_s=$timeout_s repo_head=$EXPECTED_HEAD wheel_md5=$wheel_md5 wheel_version=$version binary_class=$binary_class"
    printf 'repo_head=%s\nwheel_so_md5=%s\nwheel_version=%s\nbinary_class=%s\n' "$EXPECTED_HEAD" "$wheel_md5" "$version" "$binary_class" >"$out/arm-provenance.env"
    (
        cd "$W" || exit 1
        R70_REPO="$W" R70_EXPECTED_SO_MD5="$wheel_md5" R70_BINARY_SOURCE="R73B_${binary_class}_${version}" R70_REQUIRE_RESIDENCY=0 R70_REPS=10 R70_OUTPUT_GATE=1 "$V/bin/python" "$PROBE" "$face" "$model" "$out" unprofiled
    ) >"$A/$face-process$process-run.log" 2>&1
    rc=$?
    printf '%s\n' "$rc" >"$A/$face-process$process-run.rc"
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
