#!/bin/bash
# R270 resident-process control on the shipping build.
set -u
REPO=${REPO:?"REPO is required"}
OUT=${OUT:?"OUT is required"}
PY=${PY:-$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/bin/python}
BOX_NAME=${BOX_NAME:-}
MODEL_SRC=${MODEL_SRC:-$HOME/models/Phi-4-mini-instruct-q8full}
SHIPPING_PYROOT=${SHIPPING_PYROOT:-/var/tmp/r230-lane/python}
SHIPPING_SO=$SHIPPING_PYROOT/mlx/lib/libmlx.so
GENERATE=${GENERATE:-$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx_lm/generate.py}
CACHE=${CACHE:-$HOME/.venvs/mlx-rocm-r20-cpp-6312ad6/lib/python3.14/site-packages/mlx_lm/models/cache.py}
PROBE=$REPO/scripts/r269_probe.py
RUNNER=$(readlink -f "$0")
FINALIZE=$REPO/scripts/r270_finalize.py
HOST_DEVICE_PROBE=$REPO/scripts/host_device_probe.py
BRIEF=$REPO/evidence/p13-1218/briefs/r270.md
LOCK_PATH=${LOCK_PATH-/var/tmp/gpu.lock.1}
EXPECTED_SO=2c9dfd4e5611b5defd39e3d745d4c95d
EXPECTED_GENERATE=b6d0fc6763a7cabedff830e8ea7ab1e7
EXPECTED_CACHE=b42ec192015b9ec61f8645eed49922f7
SPECS="p1:1
p2:0
p3:0
p4:1
p5:1
p6:0"
ROUND=5
FINALIZE_REL=scripts/r270_finalize.py
BRIEF_REL=evidence/p13-1218/briefs/r270.md
PROCESS_COUNT=6
CONFIG_RELEASES=1,0,0,1,1,0
RESIDENT_PY=${RESIDENT_PY:-$HOME/.venvs/mlx-rocm-p13/bin/python}
RESIDENT_SCRIPT=${RESIDENT_SCRIPT:-$REPO/scripts/r270_resident.py}
RESIDENT_PID=
if [ "$ROUND" = "4" ]; then
    FINALIZE=$REPO/scripts/r269_round4_finalize.py
    FINALIZE_REL=scripts/r269_round4_finalize.py
    BRIEF=$REPO/evidence/p13-1218/briefs/r269-round4.md
    BRIEF_REL=evidence/p13-1218/briefs/r269-round4.md
    SPECS="p1:1
p2:1
p3:1"
    PROCESS_COUNT=3
    CONFIG_RELEASES=1,1,1
fi
export R269_ROUND="$ROUND"
if [ -z "$BOX_NAME" ]; then
    echo "R269-ABORT BOX_NAME must come from the environment"
    exit 1
fi
export BOX_NAME TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1 R269_REPO="$REPO"
record_head=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || printf 'unknown')
check_tracked() {
    label=$1
    path=$2
    rel=$3
    runtime=$(md5sum "$path" 2>/dev/null | awk '{print $1}')
    tracked=$(git -C "$REPO" show "HEAD:$rel" 2>/dev/null | md5sum | awk '{print $1}')
    match=false
    if [ -n "$runtime" ] && [ "$runtime" = "$tracked" ]; then match=true; fi
    echo "R269-EXECUTED label=$label path=$path md5=$runtime tracked_md5=$tracked head=$record_head match=$match"
    [ "$match" = true ]
}
instrument_items() {
    printf '%s\n' \
        "probe:$PROBE:scripts/r269_probe.py" \
        "runner:$RUNNER:scripts/r270_run.sh" \
        "finalizer:$FINALIZE:$FINALIZE_REL" \
        "host_device_probe:$HOST_DEVICE_PROBE:scripts/host_device_probe.py" \
        "graded_driver:$REPO/harness/run.py:harness/run.py" \
        "brief:$BRIEF:$BRIEF_REL" \
        "resident:$RESIDENT_SCRIPT:scripts/r270_resident.py"
}
if [ "${DRY:-0}" = "1" ]; then
    echo "R269-DRY repo=$REPO out=$OUT py=$PY shipping_pyroot=$SHIPPING_PYROOT lock=$LOCK_PATH hard_stop=300 attempts=1"
    dry_rc=0
    if ! PROVENANCE_PREFIX=R269 python3 "$HOST_DEVICE_PROBE"; then dry_rc=1; fi
    while IFS=: read -r label path rel; do
        check_tracked "$label" "$path" "$rel" || dry_rc=1
    done < <(instrument_items)
    for path in "$SHIPPING_SO" "$GENERATE" "$CACHE"; do
        if [ ! -f "$path" ]; then dry_rc=1; fi
    done
    if [ "$(md5sum "$SHIPPING_SO" 2>/dev/null | awk '{print $1}')" != "$EXPECTED_SO" ]; then dry_rc=1; fi
    if [ "$(md5sum "$GENERATE" 2>/dev/null | awk '{print $1}')" != "$EXPECTED_GENERATE" ]; then dry_rc=1; fi
    if [ "$(md5sum "$CACHE" 2>/dev/null | awk '{print $1}')" != "$EXPECTED_CACHE" ]; then dry_rc=1; fi
    bytes=$(find -L "$MODEL_SRC" -name '*.safetensors' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {print s+0}')
    echo "R269-DRY model=$MODEL_SRC weight_file_bytes=$bytes budget_bytes=12000000000"
    if [ "$bytes" -eq 0 ] || [ "$bytes" -gt 12000000000 ]; then dry_rc=1; fi
    while IFS=: read -r pid release; do
        echo "R269-DRY PROCESS pid=$pid face=phi4-mini release=$release gen_tokens=1 reps=10 gen8=1"
    done <<EOF
$SPECS
EOF
    echo "R269-DRY-DONE rc=$dry_rc"
    exit "$dry_rc"
fi
if [ -e "$OUT" ]; then
    echo "R269-ABORT OUT already exists; one attempt only"
    exit 1
fi
mkdir -p "$OUT"
SESSION_RAW=$OUT/session.log
EXECUTED_BLOCK=$OUT/executed.log
: > "$EXECUTED_BLOCK"
: > "$SESSION_RAW"
if ! PROVENANCE_PREFIX=R269 python3 "$HOST_DEVICE_PROBE" > "$OUT/probe.log" 2>&1; then
    cat "$OUT/probe.log" | tee -a "$SESSION_RAW"
    echo "R269-ABORT host_device_probe" | tee -a "$SESSION_RAW"
    exit 1
fi
cat "$OUT/probe.log" | tee -a "$SESSION_RAW" "$EXECUTED_BLOCK"
echo "R269-START $(date -u +%H:%M:%S) attempt=1 processes=$PROCESS_COUNT hard_stop=300 model=phi4-mini" >> "$SESSION_RAW"
{
    echo "R269-BRIEF-MD5 $(md5sum "$BRIEF" | awk '{print $1}')"
    echo "R269-WHEEL-SO-MD5 $(md5sum "$SHIPPING_SO" | awk '{print $1}')"
    echo "R269-GENERATE-PY-MD5 $(md5sum "$GENERATE" | awk '{print $1}')"
    echo "R269-CACHE-PY-MD5 $(md5sum "$CACHE" | awk '{print $1}')"
    echo "R269-CONFIG releases=$CONFIG_RELEASES reps=10 cold_excluded=1 gen8=1 lock=$LOCK_PATH"
} >> "$SESSION_RAW"
if [ "$(md5sum "$SHIPPING_SO" | awk '{print $1}')" != "$EXPECTED_SO" ] || [ "$(md5sum "$GENERATE" | awk '{print $1}')" != "$EXPECTED_GENERATE" ] || [ "$(md5sum "$CACHE" | awk '{print $1}')" != "$EXPECTED_CACHE" ]; then
    echo "R269-ABORT installed digest mismatch" | tee -a "$SESSION_RAW"
    exit 1
fi
instrument_rc=0
while IFS=: read -r label path rel; do
    line=$(check_tracked "$label" "$path" "$rel")
    rc=$?
    printf '%s\n' "$line" | tee -a "$EXECUTED_BLOCK" "$SESSION_RAW"
    if [ "$rc" -ne 0 ]; then instrument_rc=1; fi
done < <(instrument_items)
if [ "$instrument_rc" -ne 0 ]; then
    echo "R269-ABORT tracked instrument mismatch head=$record_head" | tee -a "$EXECUTED_BLOCK" "$SESSION_RAW"
    exit 1
fi
cd "$REPO" || exit 1
exec 9>"$LOCK_PATH"
if ! flock -n 9; then
    echo "R269-ABORT $LOCK_PATH held by another job" >> "$SESSION_RAW"
    exit 1
fi
LOCKED=1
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
echo "R269-HOLDER-CHECK lock=$LOCK_PATH status=ACQUIRED" | tee -a "$SESSION_RAW"
"$RESIDENT_PY" "$RESIDENT_SCRIPT" > "$OUT/resident.log" 2>&1 &
RESIDENT_PID=$!
resident_ready=0
resident_i=0
while [ "$resident_i" -lt 100 ]; do
    if grep -q 'R270-RESIDENT-READY' "$OUT/resident.log" 2>/dev/null; then resident_ready=1; break; fi
    if ! kill -0 "$RESIDENT_PID" 2>/dev/null; then break; fi
    sleep 0.1
    resident_i=$((resident_i+1))
done
if [ "$resident_ready" -ne 1 ]; then
    cat "$OUT/resident.log" | tee -a "$SESSION_RAW"
    echo "R270-ABORT resident_start" | tee -a "$SESSION_RAW"
    exit 1
fi
cat "$OUT/resident.log" | tee -a "$SESSION_RAW" "$EXECUTED_BLOCK"
echo "R270-RESIDENT-START pid=$RESIDENT_PID venv=$RESIDENT_PY script=$RESIDENT_SCRIPT bytes=209178624 start_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$SESSION_RAW" "$EXECUTED_BLOCK"
if ! PROVENANCE_PREFIX=R269 python3 "$HOST_DEVICE_PROBE" --holder phase=before > "$OUT/holder-before.log" 2>&1; then
    cat "$OUT/holder-before.log" | tee -a "$SESSION_RAW"
    echo "R269-ABORT holder_before" | tee -a "$SESSION_RAW"
    exit 1
fi
cat "$OUT/holder-before.log" | tee -a "$SESSION_RAW" "$EXECUTED_BLOCK"
run_rc=0
start_epoch=$(date +%s)
while IFS=: read -r pid release; do
    now=$(date +%s)
    if [ $((now-start_epoch)) -ge 300 ]; then
        echo "R269-STOP pid=$pid reason=hard_stop" >> "$SESSION_RAW"
        run_rc=1
        break
    fi
    bytes=$(find -L "$MODEL_SRC" -name '*.safetensors' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {print s+0}')
    mkdir -p "$OUT/$pid"
    : > "$OUT/$pid.log"
    cat "$EXECUTED_BLOCK" > "$OUT/$pid.log"
    echo "R269-PROCESS-START pid=$pid face=phi4-mini release=$release gen_tokens=1 reps=10 resolved_path=$MODEL_SRC weight_file_bytes=$bytes" | tee -a "$OUT/$pid.log" "$SESSION_RAW"
    process_wheel=$(md5sum "$SHIPPING_SO" 2>/dev/null | awk '{print $1}')
    echo "R269-PROCESS-WHEEL pid=$pid path=$SHIPPING_SO wheel_md5=$process_wheel expected=$EXPECTED_SO" | tee -a "$OUT/$pid.log" "$SESSION_RAW"
    if [ "$process_wheel" != "$EXPECTED_SO" ] || [ "$bytes" -eq 0 ]; then
        echo "R269-PROCESS-ABORT pid=$pid reason=precondition" | tee -a "$OUT/$pid.log" "$SESSION_RAW"
        run_rc=1
        break
    fi
    R269_PROCESS_ID="$pid" R269_RELEASE="$release" R269_REPS=10 R269_EXPECTED_SO_MD5="$EXPECTED_SO" R269_ALLOW_FOREIGN_HOLDER=1 \
        PYTHONPATH="$SHIPPING_PYROOT" TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1 \
        timeout 60 "$PY" "$PROBE" phi4-mini "$MODEL_SRC" "$OUT/$pid" "$release" >> "$OUT/$pid.log" 2>&1
    face_rc=$?
    arm=OFF
    if [ "$release" = "1" ]; then arm=ON; fi
    if [ -f "$OUT/$pid/phi4-mini-$arm.json" ]; then
        cp "$OUT/$pid/phi4-mini-$arm.json" "$OUT/$pid.json"
    fi
    echo "R269-PROCESS-DONE pid=$pid rc=$face_rc" | tee -a "$OUT/$pid.log" "$SESSION_RAW"
    grep -a '^R269-' "$OUT/$pid.log" | grep -v -E '^R269-(HOST|DEVICE|DEVICE-CHECKSUM|EXECUTED|HOLDER-SNAPSHOT)' >> "$SESSION_RAW" || true
    post_process_wheel=$(md5sum "$SHIPPING_SO" 2>/dev/null | awk '{print $1}')
    echo "R269-PROCESS-POSTWHEEL pid=$pid path=$SHIPPING_SO wheel_md5=$post_process_wheel expected=$EXPECTED_SO" | tee -a "$OUT/$pid.log" "$SESSION_RAW"
    if [ "$post_process_wheel" != "$EXPECTED_SO" ]; then
        run_rc=1
        break
    fi
    if [ "$face_rc" -ne 0 ]; then
        run_rc=1
    fi
done <<EOF
$SPECS
EOF
if ! PROVENANCE_PREFIX=R269 python3 "$HOST_DEVICE_PROBE" --holder phase=after > "$OUT/holder-after.log" 2>&1; then
    cat "$OUT/holder-after.log" | tee -a "$SESSION_RAW"
    echo "R269-HOLDER-ABORT after" | tee -a "$SESSION_RAW"
    run_rc=1
else
    cat "$OUT/holder-after.log" | tee -a "$SESSION_RAW"
fi
resident_pid=$RESIDENT_PID
stop_resident
echo "R270-RESIDENT-STOP pid=$resident_pid stop_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$SESSION_RAW"
if ! PROVENANCE_PREFIX=R269 python3 "$HOST_DEVICE_PROBE" --holder phase=after_teardown > "$OUT/holder-after-teardown.log" 2>&1; then
    cat "$OUT/holder-after-teardown.log" | tee -a "$SESSION_RAW"
    echo "R270-HOLDER-ABORT after_teardown" | tee -a "$SESSION_RAW"
    run_rc=1
else
    cat "$OUT/holder-after-teardown.log" | tee -a "$SESSION_RAW" "$EXECUTED_BLOCK"
fi
end_epoch=$(date +%s)
elapsed=$((end_epoch-start_epoch))
post_run_wheel=$(md5sum "$SHIPPING_SO" 2>/dev/null | awk '{print $1}')
echo "R269-POSTRUN-WHEEL path=$SHIPPING_SO wheel_md5=$post_run_wheel expected=$EXPECTED_SO" | tee -a "$SESSION_RAW"
if [ "$post_run_wheel" != "$EXPECTED_SO" ]; then run_rc=1; fi
echo "R269-DONE $(date -u +%H:%M:%S) active_card_elapsed_s=$elapsed run_rc=$run_rc" >> "$SESSION_RAW"
python3 "$FINALIZE" "$OUT" "$run_rc" > "$OUT/finalize.log" 2>&1
finalize_rc=$?
if [ "$finalize_rc" -ne 0 ]; then run_rc=1; fi
cleanup
trap - EXIT
exit "$run_rc"
