#!/bin/bash
# Cloudy RULING-4414 R278: line-REMOVED state on driver A.
set -uo pipefail
REPO=${REPO:?"REPO is required"}
OUT=${OUT:?"OUT is required"}
WRAPPER=${WRAPPER:?"WRAPPER is required"}
OBS_PROBE=${OBS_PROBE:?"OBS_PROBE is required"}
FROZEN_PROBE=${FROZEN_PROBE:?"FROZEN_PROBE is required"}
HOST_DEVICE_PROBE=${HOST_DEVICE_PROBE:-$REPO/scripts/host_device_probe.py}
PY=${PY:?"PY is required"}
MODEL_SRC=${MODEL_SRC:?"MODEL_SRC is required"}
P13_PYROOT=${P13_PYROOT:?"P13_PYROOT is required"}
SHIPPING_PYROOT=${SHIPPING_PYROOT:-/var/tmp/r230-lane/python}
LOCK_PATH=${LOCK_PATH:-/var/tmp/gpu.lock.1}
BOX_NAME=${BOX_NAME:?"BOX_NAME is required"}
EXPECTED_SO=2c9dfd4e5611b5defd39e3d745d4c95d
SHIPPING_SO=$SHIPPING_PYROOT/mlx/lib/libmlx.so
RELEASE=0
if [ -e "$OUT" ]; then
    echo "R278-ABORT OUT already exists: $OUT"
    exit 1
fi
mkdir -p "$OUT"
export BOX_NAME TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ROCR_VISIBLE_DEVICES=0
record_head=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || printf 'unknown')
printf 'R278-START iso=%s repo=%s head=%s out=%s processes=3 reps=10 cold_excluded=1 release=0 timed_path=frozen_r115\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$REPO" "$record_head" "$OUT" | tee "$OUT/session.log"
if ! PROVENANCE_PREFIX=R278 python3 "$HOST_DEVICE_PROBE" 2>&1 | tee -a "$OUT/session.log"; then
    echo "R278-ABORT host_device_probe" | tee -a "$OUT/session.log"
    exit 1
fi
for path in "$SHIPPING_SO" "$OBS_PROBE" "$FROZEN_PROBE" "$WRAPPER"; do
    if [ ! -f "$path" ]; then
        echo "R278-ABORT missing=$path" | tee -a "$OUT/session.log"
        exit 1
    fi
    printf 'R278-FILE path=%s md5=%s\n' "$path" "$(md5sum "$path" | awk '{print $1}')" | tee -a "$OUT/session.log"
done
if [ "$(md5sum "$SHIPPING_SO" | awk '{print $1}')" != "$EXPECTED_SO" ]; then
    echo "R278-ABORT shipping wheel digest mismatch" | tee -a "$OUT/session.log"
    exit 1
fi
exec 9>"$LOCK_PATH"
if ! flock -n 9; then
    echo "R278-ABORT lock held: $LOCK_PATH" | tee -a "$OUT/session.log"
    exit 1
fi
LOCKED=1
cleanup() {
    if [ "${LOCKED:-0}" = "1" ]; then
        flock -u 9
        LOCKED=0
    fi
}
trap cleanup EXIT
if ! PROVENANCE_PREFIX=R278 python3 "$HOST_DEVICE_PROBE" --holder phase=before 2>&1 | tee -a "$OUT/session.log"; then
    echo "R278-ABORT holder_before" | tee -a "$OUT/session.log"
    exit 1
fi
export PYTHONPATH="$SHIPPING_PYROOT:$P13_PYROOT"
export R269_REPO="$REPO" R269_REPS=10 R269_EXPECTED_SO_MD5="$EXPECTED_SO" R269_ALLOW_FOREIGN_HOLDER=0
export R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$EXPECTED_SO" R70_REPS=10 R70_OUTPUT_GATE=1 R70_REQUIRE_RESIDENCY=0 R70_BINARY_SOURCE=R278_line_removed_driver_a
export R115_TIMER_ARM=1 MLX_ROCM_PREFILL_CACHE_RELEASE=0
run_rc=0
start_epoch=$(date +%s)
for pid in p1 p2 p3; do
    now=$(date +%s)
    if [ $((now-start_epoch)) -ge 120 ]; then
        echo "R278-STOP pid=$pid reason=hard_stop" | tee -a "$OUT/session.log"
        run_rc=1
        break
    fi
    mkdir -p "$OUT/$pid"
    log="$OUT/$pid/process.log"
    : > "$log"
    printf 'R278-PROCESS-START pid=%s release=0 reps=10 cold_excluded=1 timed_path=frozen_r115 generation_check=attached\n' "$pid" | tee -a "$log" "$OUT/session.log"
    printf 'R278-PROCESS-WHEEL pid=%s path=%s md5=%s\n' "$pid" "$SHIPPING_SO" "$(md5sum "$SHIPPING_SO" | awk '{print $1}')" | tee -a "$log" "$OUT/session.log"
    export R269_PROCESS_ID="$pid"
    export R273_OBS_PROBE="$OBS_PROBE" R273_FROZEN_PROBE="$FROZEN_PROBE"
    printf 'R278-DRIVER pid=%s command=%s observation_md5=%s frozen_md5=%s\n' "$pid" "$WRAPPER" "$(md5sum "$OBS_PROBE" | awk '{print $1}')" "$(md5sum "$FROZEN_PROBE" | awk '{print $1}')" | tee -a "$log" "$OUT/session.log"
    timeout 60 "$PY" "$WRAPPER" phi4-mini "$MODEL_SRC" "$OUT/$pid" "$RELEASE" >> "$log" 2>&1
    face_rc=$?
    if [ -f "$OUT/$pid/phi4-mini-OFF.json" ]; then
        cp "$OUT/$pid/phi4-mini-OFF.json" "$OUT/$pid.json"
    fi
    printf 'R278-PROCESS-DONE pid=%s rc=%s\n' "$pid" "$face_rc" | tee -a "$log" "$OUT/session.log"
    grep -a '^R269-REP\|^R269-GEN8\|^R269-FACE-DONE\|^R273-INSTRUMENT' "$log" >> "$OUT/session.log" || true
    if [ "$face_rc" -ne 0 ]; then
        run_rc=1
    fi
done
if ! PROVENANCE_PREFIX=R278 python3 "$HOST_DEVICE_PROBE" --holder phase=after 2>&1 | tee -a "$OUT/session.log"; then
    echo "R278-ABORT holder_after" | tee -a "$OUT/session.log"
    run_rc=1
fi
printf 'R278-POSTWHEEL path=%s md5=%s\n' "$SHIPPING_SO" "$(md5sum "$SHIPPING_SO" | awk '{print $1}')" | tee -a "$OUT/session.log"
printf 'R278-DONE iso=%s active_card_elapsed_s=%s run_rc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(( $(date +%s)-start_epoch ))" "$run_rc" | tee -a "$OUT/session.log"
cleanup
trap - EXIT
exit "$run_rc"
