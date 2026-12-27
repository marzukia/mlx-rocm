#!/bin/bash
set -u
W="$HOME/r47-onewheel-worktree"
V="$HOME/r62-attempt1/venv"
A="$HOME/r71-attempt1"
MODEL="$HOME/models/Phi-4-mini-instruct-q8full"
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
mkdir -p "$A"
exec 9>"$HOME/gpu.lock.1"
if ! flock -n 9; then
    echo 'R71-OUTPUT-ABORT lock held' | tee -a "$A/session.log"
    exit 3
fi
use_package() {
    rm -rf "$V/lib/python3.14/site-packages/mlx"
    cp -a "$1" "$V/lib/python3.14/site-packages/mlx"
}
run_arm() {
    label=$1
    package=$2
    expected=$3
    source=$4
    use_package "$package"
    actual=$(md5sum "$V/lib/python3.14/site-packages/mlx/lib/libmlx.so")
    actual=${actual%% *}
    if test "$actual" != "$expected"; then
        echo "R71-OUTPUT-ABORT $label md5=$actual" | tee -a "$A/session.log"
        return 7
    fi
    out="$A/$label-output-raw"
    mkdir -p "$out"
    echo "R71-$label-OUTPUT-START $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$A/session.log"
    (
        cd "$W" || exit 1
        R68_REPO="$W" R68_EXPECTED_SO_MD5="$expected" R68_BINARY_SOURCE="$source" R68_REQUIRE_RESIDENCY=1 R68_REPS=1 R68_OUTPUT_GATE=1 "$V/bin/python" "$A/r68_probe.py" phi4-mini "$MODEL" "$out" unprofiled
    ) >"$A/$label-output-run.log" 2>&1
    rc=$?
    printf '%s\n' "$rc" >"$A/$label-output-run.rc"
    echo "R71-$label-OUTPUT-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$rc" | tee -a "$A/session.log"
    return 0
}
run_arm candidate "$A/candidate-mlx" c085eb7ba14f1b7352d11de7ee1bf0ed R71_CANDIDATE_0416c5a
run_arm board "$A/board-mlx" 713b00eb9bbe47ce109dfdc7c7b0a7d4 R70_BOARD_3aa55be
