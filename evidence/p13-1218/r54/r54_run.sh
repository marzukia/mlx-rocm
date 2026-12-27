#!/bin/bash
# R54 ordered two-face session. Environment supplies all box-specific paths.
set -u
: "${R54_REPO:?R54_REPO required}"
: "${R54_PY:?R54_PY required}"
: "${R54_SO:?R54_SO required}"
: "${R54_PROFILER:?R54_PROFILER required}"
: "${R54_PROMPT:?R54_PROMPT required}"
: "${GPU_LOCK:?GPU_LOCK required}"
ATTEMPT_BOUND=${ATTEMPT_BOUND:-90}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-4}
R54_FACES=${R54_FACES:-"phi4-mini mistral-7b"}
export R54_FACES
TMPDIR=${R54_TMPDIR:-/var/tmp}
PROBE=$R54_REPO/evidence/p13-1218/r54/r54_probe.py
ANALYZE=$R54_REPO/evidence/p13-1218/r54/r54_analyze.py
PHI4_MODEL=${R54_PHI4_MODEL:-$HOME/models/Phi-4-mini-instruct-q8full}
MISTRAL_MODEL=${R54_MISTRAL_MODEL:-$HOME/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5}
BASE=${R54_BASE_PREFIX:-/var/tmp/r54}-$$
export TMPDIR HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
ulimit -c 0
mkdir -p "$BASE"
: > "$BASE/attempts.log"
exec 9>"$GPU_LOCK"
if ! flock -n 9; then
    echo "R54-LOCK-HELD" | tee -a "$BASE/attempts.log"
    exit 4
fi
LOCKED=1
cleanup() { if [ "${LOCKED:-0}" = 1 ]; then flock -u 9; LOCKED=0; fi; }
trap cleanup EXIT
run_arm() {
    face=$1
    arm=$2
    model=$3
    root=$4
    raw=$root/raw
    outbase=$raw/$face-$arm
    mkdir -p "$raw" "$root/profile/$face"
    read -r start_epoch < "$root.start"
    elapsed=$(( $(date +%s) - start_epoch ))
    remaining=$((ATTEMPT_BOUND - elapsed))
    if [ "$remaining" -le 0 ]; then
        echo "R54-CAP-EXCEEDED face=$face arm=$arm" >> "$root/session.log"
        return 124
    fi
    echo "R54-ARM-START $(date -u +%Y-%m-%dT%H:%M:%SZ) face=$face arm=$arm remaining_s=$remaining" >> "$root/session.log"
    if [ "$arm" = unprofiled ]; then
        timeout "$remaining" env R54_REPO="$R54_REPO" XDG_CACHE_HOME="$root/cache" \
            "$R54_PY" "$PROBE" "$face" "$model" "$raw" "$arm" > "$outbase.log" 2>&1
    else
        timeout "$remaining" env R54_REPO="$R54_REPO" XDG_CACHE_HOME="$root/cache" \
            "$R54_PROFILER" --kernel-trace -d "$root/profile/$face" -f csv -- \
            "$R54_PY" "$PROBE" "$face" "$model" "$raw" "$arm" > "$outbase.log" 2>&1
    fi
    rc=$?
    printf '%s\n' "$rc" > "$outbase.rc"
    echo "R54-ARM-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) face=$face arm=$arm rc=$rc" >> "$root/session.log"
    return "$rc"
}
run_attempt() {
    attempt=$1
    root=$BASE-a$attempt
    mkdir -p "$root/raw" "$root/profile"
    start_epoch=$(date +%s)
    printf '%s\n' "$start_epoch" > "$root.start"
    echo "R54-START $(date -u +%Y-%m-%dT%H:%M:%SZ) attempt=$attempt bound_s=$ATTEMPT_BOUND repo=$R54_REPO" > "$root/session.log"
    {
        echo "R54-PROBE-MD5 $(md5sum "$PROBE" | awk '{print $1}')"
        echo "R54-ANALYZE-MD5 $(md5sum "$ANALYZE" | awk '{print $1}')"
        echo "R54-WHEEL-SO-MD5 $(md5sum "$R54_SO" | awk '{print $1}')"
        echo "R54-PROMPT-MD5 $(md5sum "$R54_PROMPT" | awk '{print $1}')"
        echo "R54-PROFILER path=$R54_PROFILER md5=$(md5sum "$R54_PROFILER" | awk '{print $1}')"
        echo "R54-PROFILER-BANNER"
        "$R54_PROFILER" --version 2>&1 | head -20
    } >> "$root/session.log"
    arm_rc=0
    for face in $R54_FACES; do
        if [ "$face" = phi4-mini ]; then model=$PHI4_MODEL; else model=$MISTRAL_MODEL; fi
        if run_arm "$face" unprofiled "$model" "$root"; then :; else arm_rc=$?; break; fi
    done
    if [ "$arm_rc" -eq 0 ]; then
        for face in $R54_FACES; do
            if [ "$face" = phi4-mini ]; then model=$PHI4_MODEL; else model=$MISTRAL_MODEL; fi
            if run_arm "$face" profiled "$model" "$root"; then :; else arm_rc=$?; break; fi
        done
    fi
    echo "R54-ARMS-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$arm_rc" >> "$root/session.log"
    "$R54_PY" "$ANALYZE" "$root" "$R54_REPO" "$R54_PROFILER" "$R54_SO" "$R54_PROMPT" > "$root/analyze.log" 2>&1
    analyze_rc=$?
    echo "R54-ANALYZE-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$analyze_rc" >> "$root/session.log"
    rc=$arm_rc
    if [ "$rc" -eq 0 ] && [ "$analyze_rc" -ne 0 ]; then rc=$analyze_rc; fi
    echo "R54-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$rc elapsed_s=$(( $(date +%s)-start_epoch ))" >> "$root/session.log"
    printf '%s %s %s %s\n' "$attempt" "$root" "$rc" "$analyze_rc" >> "$BASE/attempts.log"
    return "$rc"
}
last_root=
rc=0
for attempt in 1 2 3 4; do
    if [ "$attempt" -gt "$MAX_ATTEMPTS" ]; then break; fi
    if run_attempt "$attempt"; then rc=0; else rc=$?; fi
    last_root=$BASE-a$attempt
    if [ "$rc" -eq 0 ] || [ "$rc" -ne 124 ] || [ "$attempt" -ge "$MAX_ATTEMPTS" ]; then break; fi
done
printf 'R54-LATEST %s\n' "$last_root" | tee -a "$BASE/attempts.log"
cleanup
trap - EXIT
exit "$rc"
