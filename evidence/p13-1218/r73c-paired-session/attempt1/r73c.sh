#!/bin/bash
set -u
A="$HOME/r73c-attempt1"
V="$HOME/r62-attempt1/venv/bin/python"
PROBE="$A/r70_probe.py"
BOARD_MD5=7f741814096164ab1883328c11882965
ROLLBACK_MD5=67799cfa75b0c1f9fa34438880c1a712
BOARD_VERSION=0.32.3.dev20261219+6312ad6c
ROLLBACK_VERSION=0.32.3.dev20261220+bda8aaff
CAP_S=720
FACE_TIMEOUT=90
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
ulimit -c 0
mkdir -p "$A"
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then
    printf '%s\n' 'R73C-ABORT gpu.lock.1 held by another job' | tee -a "$A/session.log"
    exit 3
fi
log() { printf '%s\n' "$*" | tee -a "$A/session.log"; }
for arm in board rollback; do
    so="$A/$arm-python/mlx/lib/libmlx.so"
    if test ! -f "$so"; then
        log "R73C-ABORT missing $arm wheel $so"
        exit 4
    fi
    actual=$(md5sum "$so" | awk '{print $1}')
    if test "$arm" = board; then expected=$BOARD_MD5; else expected=$ROLLBACK_MD5; fi
    if test "$actual" != "$expected"; then
        log "R73C-ABORT $arm md5=$actual expected=$expected"
        exit 5
    fi
done
start_epoch=$(date +%s)
log "R70-SESSION-START $(date -u +%Y-%m-%dT%H:%M:%SZ)"
log "R73C-ORDER Cloudy strategy audit 4161 paired session; no build; cap=${CAP_S}s overall; ${FACE_TIMEOUT}s per arm"
log "R73C-WHEEL board md5=$BOARD_MD5 version=$BOARD_VERSION"
log "R73C-WHEEL rollback md5=$ROLLBACK_MD5 version=$ROLLBACK_VERSION"
run_arm() {
    face=$1
    model=$2
    process=$3
    arm=$4
    elapsed=$(( $(date +%s) - start_epoch ))
    remaining=$(( CAP_S - elapsed ))
    if test "$remaining" -le 0; then
        log "R73C-CAP-STOP face=$face arm=$arm process=$process elapsed_s=$elapsed"
        log "R70-SESSION-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) cap_stop=1"
        exit 124
    fi
    timeout_s=$remaining
    if test "$timeout_s" -gt "$FACE_TIMEOUT"; then timeout_s=$FACE_TIMEOUT; fi
    if test "$arm" = board; then
        expected_md5=$BOARD_MD5
        version=$BOARD_VERSION
        repo="$HOME/r73b-board-6312ad6"
    else
        expected_md5=$ROLLBACK_MD5
        version=$ROLLBACK_VERSION
        repo="$HOME/r47-onewheel-worktree"
    fi
    out="$A/$face-$arm-process$process-raw"
    mkdir -p "$out"
    log "R70-ARM-START face=$face arm=$arm process=$process timeout_s=$timeout_s repo_head=$(git -C "$repo" rev-parse HEAD) wheel_md5=$expected_md5 wheel_version=$version board_md5=$BOARD_MD5 board_version=$BOARD_VERSION rollback_md5=$ROLLBACK_MD5 rollback_version=$ROLLBACK_VERSION"
    printf 'board_md5=%s\nboard_version=%s\nrollback_md5=%s\nrollback_version=%s\nactive_arm=%s\nactive_md5=%s\nactive_version=%s\nrepo_head=%s\n' "$BOARD_MD5" "$BOARD_VERSION" "$ROLLBACK_MD5" "$ROLLBACK_VERSION" "$arm" "$expected_md5" "$version" "$(git -C "$repo" rev-parse HEAD)" >"$out/pair-provenance.env"
    (
        cd "$repo" || exit 1
        PYTHONPATH="$A/$arm-python" R70_REPO="$repo" R70_EXPECTED_SO_MD5="$expected_md5" R70_BINARY_SOURCE="R73C_${arm}_${version}" R70_REQUIRE_RESIDENCY=0 R70_REPS=10 R70_OUTPUT_GATE=1 "$V" "$PROBE" "$face" "$model" "$out" unprofiled
    ) >"$A/$face-$arm-process$process-run.log" 2>&1
    rc=$?
    printf '%s\n' "$rc" >"$A/$face-$arm-process$process-run.rc"
    if grep -q '\[gemm-decide\]' "$A/$face-$arm-process$process-run.log"; then route=present; else route=missing; fi
    printf 'route_decision_line=%s\n' "$route" >>"$out/pair-provenance.env"
    log "R70-ARM-DONE face=$face arm=$arm process=$process rc=$rc route_line=$route"
    return 0
}
run_pair() {
    face=$1
    model=$2
    run_arm "$face" "$model" 1 board
    run_arm "$face" "$model" 1 rollback
    run_arm "$face" "$model" 2 rollback
    run_arm "$face" "$model" 2 board
}
run_pair phi4-mini "$HOME/models/Phi-4-mini-instruct-q8full"
run_pair mistral-7b "$HOME/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5"
run_pair llama31-8b "$HOME/.cache/huggingface/hub/models--mlx-community--Llama-3.1-8B-Instruct-4bit/snapshots/90215b22ec18e72f623dde2ea7af4097025160e2"
run_pair llama32-3b "$HOME/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e"
log "R70-SESSION-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) elapsed_s=$(( $(date +%s) - start_epoch ))"
exit 0
