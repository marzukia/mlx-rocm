#!/bin/bash
# R276 resident-size ladder on the frozen driver-A path.
set -uo pipefail
REPO=${REPO:?"REPO is required"}
OUT=${OUT:?"OUT is required"}
RECORD_HEAD=${RECORD_HEAD:?"RECORD_HEAD is required"}
BOX_NAME=${BOX_NAME:?"BOX_NAME is required"}
WRAPPER=${WRAPPER:?"WRAPPER is required"}
P13_PYROOT=${P13_PYROOT:?"P13_PYROOT is required"}
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
OBS_PROBE=${OBS_PROBE:-$REPO/scripts/r269_probe.py}
FROZEN_PROBE=${FROZEN_PROBE:-/var/tmp/r251-driver/scripts/r115_probe.py}
HOST_DEVICE_PROBE=${HOST_DEVICE_PROBE:-$SCRIPT_DIR/host_device_probe.py}
RESIDENT_SCRIPT=${RESIDENT_SCRIPT:-$SCRIPT_DIR/r276_resident.py}
FINALIZE=${FINALIZE:-$SCRIPT_DIR/r276_finalize.py}
BRIEF=${BRIEF:-$SCRIPT_DIR/r276.md}
PY=${PY:-$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/bin/python}
RESIDENT_PY=${RESIDENT_PY:-$HOME/.venvs/mlx-rocm-p13/bin/python}
MODEL_SRC=${MODEL_SRC:-$HOME/models/Phi-4-mini-instruct-q8full}
SHIPPING_PYROOT=${SHIPPING_PYROOT:-/var/tmp/r230-lane/python}
LOCK_PATH=${LOCK_PATH:-/var/tmp/gpu.lock.1}
EXPECTED_SO=2c9dfd4e5611b5defd39e3d745d4c95d
SHIPPING_SO=$SHIPPING_PYROOT/mlx/lib/libmlx.so
RUNG_SPECS="r150:157286400:passive
r1g:1073741824:passive
r4g:4294967296:passive
ractive:1048576:active"
if [ "${DRY:-0}" = "1" ]; then
    dry_rc=0
    printf 'R276-DRY repo=%s record_head=%s out=%s rungs=4 processes_per_rung=2 reps=10 cold_excluded=1 release=0 hard_stop=180\n' "$REPO" "$RECORD_HEAD" "$OUT"
    if ! PROVENANCE_PREFIX=R276 python3 "$HOST_DEVICE_PROBE"; then dry_rc=1; fi
    for path in "$SHIPPING_SO" "$OBS_PROBE" "$FROZEN_PROBE" "$WRAPPER" "$HOST_DEVICE_PROBE" "$RESIDENT_SCRIPT" "$FINALIZE" "$BRIEF"; do
        if [ ! -f "$path" ]; then
            printf 'R276-DRY-ABORT missing=%s\n' "$path"
            dry_rc=1
        else
            printf 'R276-DRY-FILE path=%s md5=%s\n' "$path" "$(md5sum "$path" | awk '{print $1}')"
        fi
    done
    if [ "$(md5sum "$SHIPPING_SO" 2>/dev/null | awk '{print $1}')" != "$EXPECTED_SO" ]; then
        printf 'R276-DRY-ABORT shipping wheel digest mismatch\n'
        dry_rc=1
    fi
    while IFS=: read -r rung bytes mode; do
        printf 'R276-DRY-RUNG label=%s bytes=%s mode=%s processes=%s,%s\n' "$rung" "$bytes" "$mode" "${rung}a" "${rung}b"
    done <<< "$RUNG_SPECS"
    printf 'R276-DRY-DONE rc=%s\n' "$dry_rc"
    exit "$dry_rc"
fi
if [ -e "$OUT" ]; then
    printf 'R276-ABORT OUT already exists: %s\n' "$OUT"
    exit 1
fi
mkdir -p "$OUT"
SESSION=$OUT/session.log
: > "$SESSION"
export BOX_NAME TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ROCR_VISIBLE_DEVICES=0
live_head=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || printf 'unknown')
printf 'R276-START iso=%s repo=%s live_head=%s record_head=%s out=%s rungs=4 processes_per_rung=2 reps=10 cold_excluded=1 release=0 timed_path=frozen_r115 hard_stop=180\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$REPO" "$live_head" "$RECORD_HEAD" "$OUT" | tee -a "$SESSION"
if ! PROVENANCE_PREFIX=R276 python3 "$HOST_DEVICE_PROBE" 2>&1 | tee -a "$SESSION"; then
    printf 'R276-ABORT host_device_probe\n' | tee -a "$SESSION"
    exit 1
fi
for path in "$SHIPPING_SO" "$OBS_PROBE" "$FROZEN_PROBE" "$WRAPPER" "$HOST_DEVICE_PROBE" "$RESIDENT_SCRIPT" "$FINALIZE" "$BRIEF"; do
    if [ ! -f "$path" ]; then
        printf 'R276-ABORT missing=%s\n' "$path" | tee -a "$SESSION"
        exit 1
    fi
    printf 'R276-FILE path=%s md5=%s\n' "$path" "$(md5sum "$path" | awk '{print $1}')" | tee -a "$SESSION"
done
if [ "$(md5sum "$SHIPPING_SO" | awk '{print $1}')" != "$EXPECTED_SO" ]; then
    printf 'R276-ABORT shipping wheel digest mismatch\n' | tee -a "$SESSION"
    exit 1
fi
weight_bytes=$(find -L "$MODEL_SRC" -name '*.safetensors' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {print s+0}')
if [ "$weight_bytes" -eq 0 ] || [ "$weight_bytes" -gt 12000000000 ]; then
    printf 'R276-ABORT model weight budget bytes=%s\n' "$weight_bytes" | tee -a "$SESSION"
    exit 1
fi
printf 'R276-CONFIG brief_md5=%s wheel_so_md5=%s model_weight_bytes=%s lock=%s\n' "$(md5sum "$BRIEF" | awk '{print $1}')" "$EXPECTED_SO" "$weight_bytes" "$LOCK_PATH" | tee -a "$SESSION"
exec 9>"$LOCK_PATH"
if ! flock -n 9; then
    printf 'R276-ABORT lock held: %s\n' "$LOCK_PATH" | tee -a "$SESSION"
    exit 1
fi
LOCKED=1
RESIDENT_PID=
stop_resident() {
    if [ -n "${RESIDENT_PID:-}" ]; then
        kill "$RESIDENT_PID" 2>/dev/null || true
        wait "$RESIDENT_PID" 2>/dev/null || true
        RESIDENT_PID=
    fi
}
cleanup() {
    stop_resident
    if [ "${LOCKED:-0}" = "1" ]; then
        flock -u 9
        LOCKED=0
    fi
}
trap cleanup EXIT
if ! PROVENANCE_PREFIX=R276 python3 "$HOST_DEVICE_PROBE" --holder phase=before 2>&1 | tee -a "$SESSION"; then
    printf 'R276-ABORT holder_before\n' | tee -a "$SESSION"
    exit 1
fi
export PYTHONPATH="$SHIPPING_PYROOT:$P13_PYROOT"
export R269_REPO="$REPO" R269_REPS=10 R269_EXPECTED_SO_MD5="$EXPECTED_SO" R269_ALLOW_FOREIGN_HOLDER=1
export R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$EXPECTED_SO" R70_REPS=10 R70_OUTPUT_GATE=1 R70_REQUIRE_RESIDENCY=0 R70_BINARY_SOURCE=R276_resident_size_ladder
export R115_TIMER_ARM=1 MLX_ROCM_PREFILL_CACHE_RELEASE=0
run_rc=0
stopped=0
start_epoch=$(date +%s)
while IFS=: read -r rung bytes mode; do
    if [ $(( $(date +%s)-start_epoch )) -ge 180 ]; then
        printf 'R276-STOP label=%s reason=hard_stop\n' "$rung" | tee -a "$SESSION"
        stopped=1
        run_rc=1
        break
    fi
    rung_dir=$OUT/$rung
    mkdir -p "$rung_dir"
    resident_log=$rung_dir/resident.log
    : > "$resident_log"
    PYTHONPATH="$P13_PYROOT" PYTHONDONTWRITEBYTECODE=1 "$RESIDENT_PY" "$RESIDENT_SCRIPT" "$rung" "$bytes" "$mode" > "$resident_log" 2>&1 &
    RESIDENT_PID=$!
    ready=0
    resident_i=0
    while [ "$resident_i" -lt 300 ]; do
        if grep -q 'R276-RESIDENT-READY' "$resident_log" 2>/dev/null; then ready=1; break; fi
        if ! kill -0 "$RESIDENT_PID" 2>/dev/null; then break; fi
        sleep 0.1
        resident_i=$((resident_i+1))
    done
    if [ "$ready" -ne 1 ]; then
        cat "$resident_log" | tee -a "$SESSION"
        printf 'R276-RESIDENT-ABORT label=%s pid=%s\n' "$rung" "$RESIDENT_PID" | tee -a "$SESSION"
        run_rc=1
        stop_resident
        continue
    fi
    resident_pid=$RESIDENT_PID
    cat "$resident_log" >> "$SESSION"
    printf 'R276-RESIDENT-START label=%s pid=%s requested_bytes=%s mode=%s start_iso=%s\n' "$rung" "$resident_pid" "$bytes" "$mode" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$SESSION"
    if ! PROVENANCE_PREFIX=R276 python3 "$HOST_DEVICE_PROBE" --holder "phase=rung_${rung}_before" 2>&1 | tee -a "$SESSION"; then run_rc=1; fi
    for slot in a b; do
        if [ $(( $(date +%s)-start_epoch )) -ge 180 ]; then
            printf 'R276-STOP label=%s pid=%s reason=hard_stop\n' "$rung" "${rung}${slot}" | tee -a "$SESSION"
            stopped=1
            run_rc=1
            break
        fi
        pid=${rung}${slot}
        process_dir=$rung_dir/$pid
        mkdir -p "$process_dir"
        log=$process_dir/process.log
        : > "$log"
        printf 'R276-PROCESS-START pid=%s rung=%s resident_pid=%s requested_bytes=%s mode=%s release=0 reps=10 cold_excluded=1 timed_path=frozen_r115 generation_check=attached\n' "$pid" "$rung" "$resident_pid" "$bytes" "$mode" | tee -a "$log" "$SESSION"
        printf 'R276-PROCESS-WHEEL pid=%s path=%s md5=%s\n' "$pid" "$SHIPPING_SO" "$(md5sum "$SHIPPING_SO" | awk '{print $1}')" | tee -a "$log" "$SESSION"
        export R269_PROCESS_ID="$pid" R273_OBS_PROBE="$OBS_PROBE" R273_FROZEN_PROBE="$FROZEN_PROBE"
        printf 'R276-DRIVER pid=%s command=%s observation_md5=%s frozen_md5=%s\n' "$pid" "$WRAPPER" "$(md5sum "$OBS_PROBE" | awk '{print $1}')" "$(md5sum "$FROZEN_PROBE" | awk '{print $1}')" | tee -a "$log" "$SESSION"
        timeout 60 "$PY" "$WRAPPER" phi4-mini "$MODEL_SRC" "$process_dir" 0 >> "$log" 2>&1
        face_rc=$?
        if [ -f "$process_dir/phi4-mini-OFF.json" ]; then cp "$process_dir/phi4-mini-OFF.json" "$OUT/$pid.json"; fi
        printf 'R276-PROCESS-DONE pid=%s rc=%s\n' "$pid" "$face_rc" | tee -a "$log" "$SESSION"
        grep -a '^R269-REP\|^R269-GEN8\|^R269-FACE-DONE\|^R269-HOLDER-CHECK\|^R273-INSTRUMENT' "$log" >> "$SESSION" || true
        if [ "$face_rc" -ne 0 ]; then run_rc=1; fi
    done
    if ! PROVENANCE_PREFIX=R276 python3 "$HOST_DEVICE_PROBE" --holder "phase=rung_${rung}_after" 2>&1 | tee -a "$SESSION"; then run_rc=1; fi
    printf 'R276-RESIDENT-STOP label=%s pid=%s stop_iso=%s\n' "$rung" "$resident_pid" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$SESSION"
    stop_resident
    if [ "$stopped" -eq 1 ]; then break; fi
done <<< "$RUNG_SPECS"
if ! PROVENANCE_PREFIX=R276 python3 "$HOST_DEVICE_PROBE" --holder phase=after_teardown 2>&1 | tee -a "$SESSION"; then run_rc=1; fi
printf 'R276-POSTWHEEL path=%s md5=%s\n' "$SHIPPING_SO" "$(md5sum "$SHIPPING_SO" | awk '{print $1}')" | tee -a "$SESSION"
if [ "$(md5sum "$SHIPPING_SO" | awk '{print $1}')" != "$EXPECTED_SO" ]; then run_rc=1; fi
printf 'R276-DONE iso=%s active_card_elapsed_s=%s run_rc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(( $(date +%s)-start_epoch ))" "$run_rc" | tee -a "$SESSION"
python3 "$FINALIZE" "$OUT" "$run_rc" > "$OUT/finalize.log" 2>&1
finalize_rc=$?
if [ "$finalize_rc" -ne 0 ]; then run_rc=1; fi
cleanup
trap - EXIT
exit "$run_rc"
