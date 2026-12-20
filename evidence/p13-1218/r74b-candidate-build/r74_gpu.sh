#!/bin/bash
set -u
A="${R74_ATTEMPT_DIR:-$HOME/r74b-attempt1}"
V="$HOME/r62-attempt1/venv/bin/python"
PROBE="$A/r70_probe.py"
ANALYZER="$A/r74_analyze.py"
BOARD_MD5=7f741814096164ab1883328c11882965
BOARD_VERSION=0.32.3.dev20261219+6312ad6c
CAP_S=90
FACE_TIMEOUT=90
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
ulimit -c 0
mkdir -p "$A/board-python"
if test ! -e "$A/board-python/mlx"; then ln -s "$HOME/r63-attempt4/board-mlx" "$A/board-python/mlx"; fi
if test ! -f "$A/candidate-python/mlx/lib/libmlx.so"; then
    printf '%s\n' 'R74-GPU-ABORT candidate package missing' | tee -a "$A/session.log"
    exit 4
fi
candidate_md5=$(md5sum "$A/candidate-python/mlx/lib/libmlx.so" | awk '{print $1}')
recorded_md5=$(cat "$A/wheel.so.md5")
if test "$candidate_md5" != "$recorded_md5"; then
    printf '%s\n' "R74-GPU-ABORT candidate md5 mismatch $candidate_md5 versus $recorded_md5" | tee -a "$A/session.log"
    exit 5
fi
candidate_version=$(PYTHONPATH="$A/candidate-python" "$V" -c 'import importlib.metadata; print(importlib.metadata.version("mlx"))')
recorded_version=$(cat "$A/wheel.version")
if test "$candidate_version" != "$recorded_version"; then
    printf '%s\n' "R74-GPU-ABORT candidate version mismatch $candidate_version versus $recorded_version" | tee -a "$A/session.log"
    exit 6
fi
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then
    printf '%s\n' 'R74-GPU-ABORT gpu.lock.1 held by another job' | tee -a "$A/session.log"
    exit 7
fi
log() { printf '%s\n' "$*" | tee -a "$A/session.log"; }
start_epoch=$(date +%s)
log "R70-SESSION-START $(date -u +%Y-%m-%dT%H:%M:%SZ)"
log "R74-GPU-ORDER phi4-mini only; bit-exact first; cap=${CAP_S}s; four arms"
log "R74-GPU-WHEEL board md5=$BOARD_MD5 version=$BOARD_VERSION"
log "R74-GPU-WHEEL candidate md5=$candidate_md5 version=$candidate_version"
run_arm() {
    arm=$1
    process=$2
    elapsed=$(( $(date +%s) - start_epoch ))
    remaining=$(( CAP_S - elapsed ))
    if test "$remaining" -le 0; then
        log "R74-CAP-STOP arm=$arm process=$process elapsed_s=$elapsed"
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
        expected_md5=$candidate_md5
        version=$candidate_version
        repo="$HOME/r74-candidate-854b80b"
    fi
    out="$A/phi4-mini-$arm-process$process-raw"
    mkdir -p "$out"
    log "R70-ARM-START face=phi4-mini arm=$arm process=$process timeout_s=$timeout_s repo_head=$(git -C "$repo" rev-parse HEAD) wheel_md5=$expected_md5 wheel_version=$version board_md5=$BOARD_MD5 board_version=$BOARD_VERSION candidate_md5=$candidate_md5 candidate_version=$candidate_version"
    printf 'board_md5=%s\nboard_version=%s\ncandidate_md5=%s\ncandidate_version=%s\nactive_arm=%s\nactive_md5=%s\nactive_version=%s\nrepo_head=%s\n' "$BOARD_MD5" "$BOARD_VERSION" "$candidate_md5" "$candidate_version" "$arm" "$expected_md5" "$version" "$(git -C "$repo" rev-parse HEAD)" >"$out/pair-provenance.env"
    (
        cd "$repo" || exit 1
        PYTHONPATH="$A/$arm-python" R70_REPO="$repo" R70_EXPECTED_SO_MD5="$expected_md5" R70_BINARY_SOURCE="R74_${arm}_${version}" R70_REQUIRE_RESIDENCY=0 R70_REPS=10 R70_OUTPUT_GATE=1 "$V" "$PROBE" phi4-mini "$HOME/models/Phi-4-mini-instruct-q8full" "$out" unprofiled
    ) >"$A/phi4-mini-$arm-process$process-run.log" 2>&1
    rc=$?
    printf '%s\n' "$rc" >"$A/phi4-mini-$arm-process$process-run.rc"
    if grep -q '\[gemm-decide\]' "$A/phi4-mini-$arm-process$process-run.log"; then route=present; else route=missing; fi
    if grep -q '\[wmma-layout\] dynamic_smem=32768 scratch_bytes=' "$A/phi4-mini-$arm-process$process-run.log"; then layout=present; else layout=missing; fi
    printf 'route_decision_line=%s\nlayout_proof=%s\n' "$route" "$layout" >>"$out/pair-provenance.env"
    log "R70-ARM-DONE face=phi4-mini arm=$arm process=$process rc=$rc route_line=$route layout_proof=$layout"
    return 0
}
run_arm board 1
run_arm candidate 1
"$V" "$ANALYZER" --gates-only "$A" >"$A/gates-only.json" 2>&1
gate_rc=$?
if test "$gate_rc" -ne 0; then
    log "R74-GATE-STOP rc=$gate_rc no wall scored"
    log "R70-SESSION-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) gate_stop=1"
    exit "$gate_rc"
fi
log 'R74-GATES-PASS bit-exact output and layout proof'
run_arm candidate 2
run_arm board 2
"$V" "$ANALYZER" "$A" >"$A/analyzer.out" 2>&1
analyze_rc=$?
if test "$analyze_rc" -ne 0; then exit "$analyze_rc"; fi
log "R70-SESSION-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) elapsed_s=$(( $(date +%s) - start_epoch ))"
exit 0
