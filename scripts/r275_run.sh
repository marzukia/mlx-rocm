#!/bin/bash
# R275 alternating original-driver and harness-driver control.
set -u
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
if [ -e "$OUT" ]; then
    echo "R275-ABORT OUT already exists: $OUT"
    exit 1
fi
mkdir -p "$OUT"
export BOX_NAME TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ROCR_VISIBLE_DEVICES=0
record_head=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || printf 'unknown')
printf 'R275-START iso=%s repo=%s head=%s out=%s processes=4 reps=10 cold_excluded=1 release=1 order=A1,B1,B2,A2\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$REPO" "$record_head" "$OUT" | tee "$OUT/session.log"
PROVENANCE_PREFIX=R275 python3 "$HOST_DEVICE_PROBE" | tee -a "$OUT/session.log"
for path in "$SHIPPING_SO" "$OBS_PROBE" "$FROZEN_PROBE" "$WRAPPER"; do
    if [ ! -f "$path" ]; then
        echo "R275-ABORT missing=$path" | tee -a "$OUT/session.log"
        exit 1
    fi
    printf 'R275-FILE path=%s md5=%s\n' "$path" "$(md5sum "$path" | awk '{print $1}')" | tee -a "$OUT/session.log"
done
if [ "$(md5sum "$SHIPPING_SO" | awk '{print $1}')" != "$EXPECTED_SO" ]; then
    echo "R275-ABORT shipping wheel digest mismatch" | tee -a "$OUT/session.log"
    exit 1
fi
exec 9>"$LOCK_PATH"
if ! flock -n 9; then
    echo "R275-ABORT lock held: $LOCK_PATH" | tee -a "$OUT/session.log"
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
PROVENANCE_PREFIX=R275 python3 "$HOST_DEVICE_PROBE" --holder phase=before | tee -a "$OUT/session.log"
export PYTHONPATH="$SHIPPING_PYROOT:$P13_PYROOT"
export R269_REPO="$REPO" R269_REPS=10 R269_EXPECTED_SO_MD5="$EXPECTED_SO" R269_ALLOW_FOREIGN_HOLDER=0
export R70_REPO="$REPO" R70_EXPECTED_SO_MD5="$EXPECTED_SO" R70_REPS=10 R70_OUTPUT_GATE=1 R70_REQUIRE_RESIDENCY=0 R70_BINARY_SOURCE=R275_alternating_driver
export R115_TIMER_ARM=1 MLX_ROCM_PREFILL_CACHE_RELEASE=1
run_rc=0
start_epoch=$(date +%s)
round=1
position=1
for spec in A1:A B1:B B2:B A2:A; do
    pid=${spec%%:*}
    driver=${spec##*:}
    now=$(date +%s)
    if [ $((now-start_epoch)) -ge 120 ]; then
        echo "R275-STOP pid=$pid reason=hard_stop" | tee -a "$OUT/session.log"
        run_rc=1
        break
    fi
    mkdir -p "$OUT/$pid"
    log="$OUT/$pid/process.log"
    : > "$log"
    printf 'R275-PROCESS-START pid=%s driver=%s round=%s position=%s release=1 reps=10 cold_excluded=1\n' "$pid" "$driver" "$round" "$position" | tee -a "$log" "$OUT/session.log"
    printf 'R275-PROCESS-WHEEL pid=%s path=%s md5=%s\n' "$pid" "$SHIPPING_SO" "$(md5sum "$SHIPPING_SO" | awk '{print $1}')" | tee -a "$log" "$OUT/session.log"
    export R269_PROCESS_ID="$pid"
    if [ "$driver" = "A" ]; then
        export R273_OBS_PROBE="$OBS_PROBE" R273_FROZEN_PROBE="$FROZEN_PROBE"
        command=$WRAPPER
    else
        unset R273_OBS_PROBE R273_FROZEN_PROBE
        command=$OBS_PROBE
    fi
    printf 'R275-DRIVER pid=%s driver=%s command=%s observation_md5=%s frozen_md5=%s\n' "$pid" "$driver" "$command" "$(md5sum "$OBS_PROBE" | awk '{print $1}')" "$(md5sum "$FROZEN_PROBE" | awk '{print $1}')" | tee -a "$log" "$OUT/session.log"
    timeout 60 "$PY" "$command" phi4-mini "$MODEL_SRC" "$OUT/$pid" 1 >> "$log" 2>&1
    face_rc=$?
    if [ -f "$OUT/$pid/phi4-mini-ON.json" ]; then
        cp "$OUT/$pid/phi4-mini-ON.json" "$OUT/$pid.json"
    fi
    printf 'R275-PROCESS-DONE pid=%s driver=%s rc=%s\n' "$pid" "$driver" "$face_rc" | tee -a "$log" "$OUT/session.log"
    grep -a '^R269-REP\|^R269-GEN8\|^R269-FACE-DONE\|^R273-INSTRUMENT' "$log" >> "$OUT/session.log" || true
    if [ "$face_rc" -ne 0 ]; then
        run_rc=1
    fi
    if [ "$position" = "2" ]; then
        round=$((round+1))
        position=1
    else
        position=2
    fi
done
PROVENANCE_PREFIX=R275 python3 "$HOST_DEVICE_PROBE" --holder phase=after | tee -a "$OUT/session.log"
printf 'R275-POSTWHEEL path=%s md5=%s\n' "$SHIPPING_SO" "$(md5sum "$SHIPPING_SO" | awk '{print $1}')" | tee -a "$OUT/session.log"
printf 'R275-DONE iso=%s active_card_elapsed_s=%s run_rc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(( $(date +%s)-start_epoch ))" "$run_rc" | tee -a "$OUT/session.log"
cleanup
trap - EXIT
exit "$run_rc"
