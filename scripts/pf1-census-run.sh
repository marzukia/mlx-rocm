#!/bin/bash
# PF-1 CENSUS runner (helium, GPU[1] pinned = HIP_VISIBLE_DEVICES=1, NO build,
# the d89/t3368 vehicles read-only). Base: the t3376_arm_rows.sh OFFICIAL
# invocation VERBATIM (the record 385.4 leg) + the L1b INSTR pattern
# (l1b_wrap.py + the 85e06ea8 t3316prof.py, per-kernel/per-shape ms without a
# build) + the L1-PRE/L1b box discipline (one flock hold, placement probe,
# 150 ms clock sampler, ledgers PRE/POST/EXIT).
#
# Sections (ONE flock hold on gpu.lock.1 - the per-card lock for the GPU[1]
# battery card; the legacy single gpu.lock + gauntlet-gpu-t3298.lock are the
# other lanes' files and are pre-checked FREE, not held here):
#   P0  CU-count named source (WAVE-21 F1): cu-probe (hipDeviceGetAttribute)
#       + hipGetDeviceProperties (ctypes) + the wheel's own bound line.
#   P1  placement probe (2 GiB hold -> which rocm-smi index = the battery card).
#   S1  OFFICIAL RECORD: the t3376_arm_rows.sh OFFICIAL env VERBATIM
#       (PYTHONPATH=wheel-t3368/staged, MLX_MMQ_CFG=1, MLX_ROCM_M4ROWEXACT=0,
#       MLX_ROCM_SDPA_S4VA=1, T3298_CHUNK_SIZE=512, ROUNDS=4, PREWARM=1)
#       = the G1 canary (the 385.4 +/- class must land here).
#   S2  INSTR CENSUS: the same vehicle + env through l1b_wrap (PREWARM=1
#       ROUNDS=1) -> the per-shape table + class buckets + scope walls.
#   S3  OFFICIAL D89-BARE: the t3376 env with the PYTHONPATH staging REMOVED
#       (the venv d89fe540 lib) = the wheel-confounder arm (one variable).
# Floor cited (NOT re-measured, per the L1b delta (d)): L1-PRE sustained
# 579.3-586.7 GB/s (16 GB 581.0-581.7 / 32 GB 586.4-586.7, 11-29 12:0xZ).
set -u
R=/home/andryo/gauntlet-results/t34XX-prefill-parity-pf1-census
mkdir -p "$R"
B=/home/andryo/gauntlet-mlx-bench
D=/home/andryo/mlx-rocm-dev
L1B=/home/andryo/gauntlet-results/t34XX-decode-gap-l1b-per-shape-ms
PY=/home/andryo/gauntlet-vehicle-venv/bin/python
VP=/home/andryo/gauntlet-vehicle-venv/lib/python3.14/site-packages
STAGE=/home/andryo/wheel-t3368/staged
P4=/home/andryo/h27b-bench/prompts/p4096.txt
M=/home/andryo/models/Qwen3.8-27B-4bit
LOG=$R/battery.log
CL=$R/clocks.log
# t3376_arm_rows.sh env VERBATIM (the record invocation)
ENV="env -i PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin HOME=/andryo TMPDIR=/var/tmp/mlxbench PYTHONPATH=$STAGE CPATH=/home/andryo/h27b-bench/rocmroot/opt/rocm-7.2.0/include ROCM_HOME=/home/andryo/h27b-bench/rocmroot/opt/rocm ROCM_PATH=/home/andryo/h27b-bench/rocmroot/opt/rocm HCC_AMDGPU_TARGET=gfx1201 HIP_VISIBLE_DEVICES=1 ROCBLASLT_DIR=/home/andryo/h27b-bench/rocmbundle/rocblas/library LD_LIBRARY_PATH=/home/andryo/h27b-bench/rocmroot/usr/lib/x86_64-linux-gnu:/home/andryo/h27b-bench/rocmroot/opt/rocm-7.2.0/lib"
# S3 arm: identical except the staging shadow (the d89 venv lib resolves)
ENVD="${ENV/PYTHONPATH=$STAGE /}"

log() { echo "$(date -u +%FT%TZ) $* epoch=$(date +%s)" | tee -a "$LOG"; }
md5ledger() { log "MD5-LEDGER[$1]:"; md5sum "$STAGE/mlx/lib/libmlx.so" "$STAGE/mlx/core.cpython-314-x86_64-linux-gnu.so" "$VP/mlx/lib/libmlx.so" "$VP/mlx/core.cpython-314-x86_64-linux-gnu.so" >> "$LOG" 2>&1; }
serveled() { log "SERVE[$1]:"; ps -o pid,user,stat,cmd -p 425267,426079 >> "$LOG" 2>&1; ps aux | grep -iE "vllm|serve" | grep -v grep | head -4 >> "$LOG" 2>&1; curl -s -m 3 -o /dev/null -w "health=%{http_code}\n" http://127.0.0.1:8000/health >> "$LOG" 2>&1; }
boxstat() { log "BOXSTATE[$1]:"; rocm-smi --showmeminfo vram 2>/dev/null | grep -E "GPU\[0\]|GPU\[1\]" | sed -E "s/GPU\[0\]/G0 /; s/GPU\[1\]/G1 /" >> "$LOG"; rocm-smi --showuse --showmemuse 2>/dev/null | grep -E "GPU\[0\]|GPU\[1\]" | sed -E "s/GPU\[0\]/G0 /; s/GPU\[1\]/G1 /" | tr -s " \t" " " >> "$LOG"; /usr/bin/free -g | awk '/Mem:/{print "hostmem avail=" $7 "G"}' >> "$LOG"; }
treeledger() { log "GAUNTLET-TREE[$1]:"; (cd "$B" && find . -type f | sort | xargs md5sum 2>/dev/null | md5sum) >> "$LOG"; df -h /home | tail -1 >> "$LOG"; }

rm -f "$LOG" "$CL" "$R/place-probe.out"

# --- pre-checks: the other lanes' locks FREE, serve state, pre ledgers ---
log "=== PF1-CENSUS-PRE $(date -u +%FT%TZ) pid=$$"
stat -c "%n mtime=%y" /home/andryo/gpu.lock /home/andryo/gauntlet-gpu-t3298.lock /home/andryo/gpu.lock.1 >> "$LOG" 2>&1
flock -n /home/andryo/gpu.lock true && log "gpu.lock=FREE" || { log "LOCK-BUSY-ABORT (legacy gpu.lock held - the decode lane)"; exit 1; }
flock -n /home/andryo/gauntlet-gpu-t3298.lock true && log "t3298.lock=FREE" || { log "T3298-LOCK-BUSY-ABORT"; exit 1; }
serveled PRE
boxstat PRE
md5ledger PRE
log "VEHICLE-MD5:"; md5sum "$B/wrap_mtp27b.py" "$D/t3298-k2arm-gate.py" "$B/qwen3_5_tree.py" "$L1B/l1b_wrap.py" "$L1B/t3316prof.py" "$P4" "$M/model.safetensors.index.json" >> "$LOG" 2>&1
treeledger PRE

# --- the ONE flock hold for the whole leg on the PER-CARD lock ---
exec 9>/home/andryo/gpu.lock.1
if ! flock -n 9; then log "GPU1-LOCK-BUSY-ABORT"; exit 1; fi
trap 'flock -u 9' EXIT
log "LOCK-HELD gpu.lock.1 $(date -u +%FT%TZ)"

# --- P0: the CU-count named source (WAVE-21 F1) ---
log "P0-CU-START"
cat > "$R/cu-probe.py" <<'CUEOF'
import ctypes
for _c in ("libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.7.15.0-0000000"):
    try:
        lib = ctypes.CDLL(_c); break
    except OSError:
        pass
else:
    print("CU-PROBE-NO-LIB"); raise SystemExit(1)
v = ctypes.c_int(0)
r = lib.hipDeviceGetAttribute(ctypes.byref(v), 13, 0)  # hipDeviceAttributeMultiprocessorCount
print(f"CIPROC-RC={r} CU_COUNT={v.value}", flush=True)
# leaner: query the attributes we need directly (13 = the L3 banked probe's
# enum (returned 0 on this box); 16 = cudaDevAttrMultiProcessorCount class;
# 8 = sharedMemPerBlock; 10 = warpSize)
for name, attr in (("MULTIPROC13", 13), ("MULTIPROC16", 16), ("MAXSHARED", 8), ("WARP", 10)):
    vv = ctypes.c_int(0)
    lib.hipDeviceGetAttribute(ctypes.byref(vv), attr, 0)
    print(f"ATTR-{name}={vv.value}", flush=True)
CUEOF
$ENV "$PY" "$R/cu-probe.py" >> "$LOG" 2>&1
log "P0 rc=$? (the wheel bound line = the primary named source; it prints on every section's stdout)"

# clock sampler for the whole leg (the L1-PRE/L1b class, ~150 ms cadence)
( "$PY" "$L1B/clock-sampler.py" "$CL" 1200 ) &
SPID=$!
sleep 3

# --- P1: placement probe (which rocm-smi index = the battery card) ---
log "PLACE-PROBE-START"
cat > "$R/place-probe.py" <<'PEOF'
import time
import mlx.core as mx
a = mx.zeros((2**29,), dtype=mx.float32)
mx.eval(a)
print("PLACE-ALLOC-OK 2GiB HOLDING 15s", flush=True)
time.sleep(15)
del a
print("PLACE-FREE-OK", flush=True)
PEOF
rocm-smi --showmemuse 2>/dev/null | grep "GPU Memory Allocated" | sed "s/^/G-PRE /" >> "$LOG"
( $ENV "$PY" "$R/place-probe.py" > "$R/place-probe.out" 2>&1 ) &
PSPID=$!
sleep 9
rocm-smi --showmemuse 2>/dev/null | grep "GPU Memory Allocated" | sed "s/^/G-MID /" >> "$LOG"
wait $PSPID
cat "$R/place-probe.out" >> "$LOG" 2>&1
sleep 2
rocm-smi --showmemuse 2>/dev/null | grep "GPU Memory Allocated" | sed "s/^/G-POST /" >> "$LOG"
log "PLACE-PROBE-DONE (battery card = the G-MID delta)"

# --- S1: OFFICIAL RECORD (the G1 canary, the t3376 invocation VERBATIM) ---
LOG2=$R/official.log
rm -f "$LOG2"
log "S1-OFFICIAL-RECORD-START $(date -u +%FT%TZ)"
$ENV T3298_PREWARM=1 T3298_ROUNDS=4 T3298_CLEAR_BEFORE_DECODE=1 T3298_CHUNK_SIZE=512 \
  MLX_MTP=4 MTP6_PREFILL_FILL=1 MTP_4BIT=1 MTP_MAX_TOKENS=256 \
  MTP6_DRAFT_HEAD=bf16 MTP6_HEAD_H=postnorm MLX_ROCM_SDPA_S4VA=1 MLX_MMQ_CFG=1 \
  MLX_ROCM_M4ROWEXACT=0 \
  MTP_MODEL="$M" MTP6_PROMPT="$(cat "$P4")" \
  TREE_Q5="$B/qwen3_5_tree.py" BENCH_PY="$D/t3298-k2arm-gate.py" \
  "$PY" "$B/wrap_mtp27b.py" > "$LOG2" 2>&1
rc=$?
log "S1 rc=$rc"
grep -E "T3298-ROUND|T3298-PREFILL|PREFILL_FILL|INJECT_OK|SIDECAR_OK|WRAP|PEAK|bound HIP" "$LOG2" | head -40 >> "$LOG"
log "S1-DGEMM-LINES=$(grep -c '^\[dgemm\]' "$LOG2" 2>/dev/null) CFGQ4K-LINES=$(grep -c '^\[cfgq4k\]' "$LOG2" 2>/dev/null)"
# the mmq dispatch evidence: per-shape [cfgq4k] counts (the mmq_q4k_g64 routing)
grep "^\[cfgq4k\]" "$LOG2" 2>/dev/null | sed "s/.*M=\([0-9]*\) N=\([0-9]*\) K=\([0-9]*\) cc=\([0-9]*\).*/M=\1 N=\2 K=\3 cc=\4/" | sort | uniq -c | sort -rn > "$R/dispatch-s1.txt"
log "S1-DISPATCH-TABLE:"; cat "$R/dispatch-s1.txt" >> "$LOG" 2>&1
md5ledger POST-S1

# --- S2: INSTR CENSUS (the L1b pattern on the record vehicle) ---
cp "$L1B/l1b_wrap.py" "$R/l1b_wrap.py"
cp "$L1B/t3316prof.py" "$R/t3316prof.py"
md5sum "$R/l1b_wrap.py" "$R/t3316prof.py" >> "$LOG"
LOG3=$R/instr.log
rm -f "$LOG3"
run_instr() {
  log "S2-INSTR-START $(date -u +%FT%TZ)"
  $ENV T3298_PREWARM=1 T3298_ROUNDS=1 T3298_CLEAR_BEFORE_DECODE=1 T3298_CHUNK_SIZE=512 \
    MLX_MTP=4 MTP6_PREFILL_FILL=1 MTP_4BIT=1 MTP_MAX_TOKENS=256 \
    MTP6_DRAFT_HEAD=bf16 MTP6_HEAD_H=postnorm MLX_ROCM_SDPA_S4VA=1 MLX_MMQ_CFG=1 \
    MLX_ROCM_M4ROWEXACT=0 \
    MTP_MODEL="$M" MTP6_PROMPT="$(cat "$P4")" \
    T3316_PROF_OUT="$R/pf1-prof.json" \
    TREE_Q5="$B/qwen3_5_tree.py" BENCH_PY="$D/t3298-k2arm-gate.py" \
    "$PY" "$R/l1b_wrap.py" > "$LOG3" 2>&1
  local rc=$?
  log "S2 rc=$rc"
  return $rc
}
run_instr
if [ "$?" -ne 0 ] || [ ! -s "$R/pf1-prof.json" ]; then
  log "S2-RETRY (one retry max, the L1b kill-face pattern)"
  rm -f "$R/pf1-prof.json"
  sleep 30
  run_instr
fi
grep -E "T3298-ROUND|T3298-PREFILL|PREFILL_FILL|INJECT_OK|SIDECAR_OK|WRAP|PEAK|bound HIP|REPACK-PROBE|PROF-DONE|Traceback|Error|HBM full|Unable to allocate" "$LOG3" | grep -v '\[cfgq4k\]\|\[launch4k\]\|\[dgemm\]' | head -30 >> "$LOG"
log "S2-DGEMM-LINES=$(grep -c '^\[dgemm\]' "$LOG3" 2>/dev/null) CFGQ4K-LINES=$(grep -c '^\[cfgq4k\]' "$LOG3" 2>/dev/null)"
grep "^\[cfgq4k\]" "$LOG3" 2>/dev/null | sed "s/.*M=\([0-9]*\) N=\([0-9]*\) K=\([0-9]*\) cc=\([0-9]*\).*/M=\1 N=\2 K=\3 cc=\4/" | sort | uniq -c | sort -rn > "$R/dispatch-s2.txt"
log "S2-DISPATCH-TABLE:"; cat "$R/dispatch-s2.txt" >> "$LOG" 2>&1
md5ledger POST-S2

# --- S3: OFFICIAL D89-BARE (the wheel-confounder arm; t3376 env minus staging) ---
LOG4=$R/official-d89.log
rm -f "$LOG4"
log "S3-OFFICIAL-D89-START $(date -u +%FT%TZ)"
$ENVD T3298_PREWARM=1 T3298_ROUNDS=4 T3298_CLEAR_BEFORE_DECODE=1 T3298_CHUNK_SIZE=512 \
  MLX_MTP=4 MTP6_PREFILL_FILL=1 MTP_4BIT=1 MTP_MAX_TOKENS=256 \
  MTP6_DRAFT_HEAD=bf16 MTP6_HEAD_H=postnorm MLX_ROCM_SDPA_S4VA=1 MLX_MMQ_CFG=1 \
  MLX_ROCM_M4ROWEXACT=0 \
  MTP_MODEL="$M" MTP6_PROMPT="$(cat "$P4")" \
  TREE_Q5="$B/qwen3_5_tree.py" BENCH_PY="$D/t3298-k2arm-gate.py" \
  "$PY" "$B/wrap_mtp27b.py" > "$LOG4" 2>&1
rc3=$?
log "S3 rc=$rc3"
grep -E "T3298-ROUND|T3298-PREFILL|PREFILL_FILL|INJECT_OK|SIDECAR_OK|WRAP|PEAK|bound HIP" "$LOG4" | head -40 >> "$LOG"
grep "^\[cfgq4k\]" "$LOG4" 2>/dev/null | sed "s/.*M=\([0-9]*\) N=\([0-9]*\) K=\([0-9]*\) cc=\([0-9]*\).*/M=\1 N=\2 K=\3 cc=\4/" | sort | uniq -c | sort -rn > "$R/dispatch-s3.txt"
log "S3-DISPATCH-TABLE:"; cat "$R/dispatch-s3.txt" >> "$LOG" 2>&1
md5ledger POST-S3

# --- post ledgers ---
kill $SPID 2>/dev/null; wait $SPID 2>/dev/null
tail -3 "$CL" >> "$LOG"
serveled POST
boxstat POST
treeledger POST
md5ledger EXIT
log "BOX-EXIT-LEDGER:"
stat -c "%n mtime=%y" /home/andryo/gpu.lock /home/andryo/gauntlet-gpu-t3298.lock /home/andryo/gpu.lock.1 >> "$LOG" 2>&1
rm -rf /var/tmp/mlxbench 2>/dev/null
df -h /home | tail -1 >> "$LOG"
flock -u 9
log "=== PF1-CENSUS-DONE $(date -u +%FT%TZ) (lock released)"
