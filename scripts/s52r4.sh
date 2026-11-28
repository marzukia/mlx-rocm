#!/bin/bash
# S5-2 RUN 4 STEP 1: the host-side depth-growth RCA session. ONE detached
# flock-held GPU session (the s52trd.sh / run-2 standing pattern). NO SDK
# preload on any leg (all md5 gates are NO-SDK; the run-3 finding: the
# rocprofiler-SDK preload changes the token stream on the C1 wheel — the
# control wheel is the gate vehicle here, but the NO-SDK rule binds
# regardless). NO wheel build (the host counters are the LD_PRELOAD
# pure-logging hostprobe shim + the c7run-r4 boundary markers; the wheel
# is never touched — lib md5 ledgered pre/post).
#
# Legs (one session, back-to-back, 15 s --showclocks + --showperf clock
# cadence + VRAM line per leg — the run-1 pattern, NOT --showclockinf;
# depth-scaled timeouts per the S4(2) first-fire lesson):
#   SANITY  — sampler validation (the known-nonzero baseline, run-2
#            samval-first pattern) + the shim nonzero baseline (a 2 GiB
#            D2H readback + re-read eval: 21 chunks expected in each
#            direction (20x100 MB + 48 MB tail, each on a fresh stream)) + the shim-neutrality pair CAL-A/CAL-B
#            (maxtok=2, no-shim vs shim, md5 must match)
#   L1      — stock M64 (venv-ar cdb74a5794, MLX_KQFILE_MMQ_M1=1,
#            RELEASE_SHADOW unset) + shim + boundaries; md5 gate 387b252b
#   L2      — stock M128 (same vehicle + env, WARMUP=100 convention,
#            steady = steps >= 100); md5 gate 23558e8f
#   L3      — shadow M64 (same vehicle + MLX_ROCM_RELEASE_SHADOW=1);
#            md5 gate 387b252b (t3621: stock/shadow identical streams on
#            the control wheel); rc=139 tail segfault = the expected
#            named defect (t3621, reproduced 2x) — the MD5 line is what
#            the gate reads
set -uo pipefail
O=/home/andryo/s52r4
PY=/home/andryo/venv-ar/bin/python
LIB=/home/andryo/venv-ar/lib/python3.14/site-packages/mlx/lib/libmlx.so
SMI=/opt/rocm/bin/rocm-smi
HP=/home/andryo/s52r4/hostprobe.so
C7=/home/andryo/c7flipab/c7run-r4.py
mkdir -p $O
exec 9>/home/andryo/gpu.lock
flock -w 300 9 || { echo "S52R4-LOCK-FAIL $(date -u +%FT%TZ)"; exit 1; }
echo "S52R4-START $(date -u +%FT%TZ)"
fuser /dev/kfd 2>/dev/null && { echo "S52R4-KFD-BUSY-ABORT $(date -u +%FT%TZ)"; flock -u 9; exit 1; }

echo "PROV venv-ar lib md5=$(md5sum $LIB | cut -d' ' -f1)"
echo "PROV venv-ar dist-info=$(ls /home/andryo/venv-ar/lib/python3.14/site-packages/ | grep -a 'mlx-0.32.3' | head -1)"
echo "PROV model sha256=$(sha256sum /home/andryo/models/Qwen3.8-27B-Q2_K-plain.gguf | cut -d' ' -f1)"
echo "PROV prompt bytes=$(wc -c < /home/andryo/d500x-20261115/prompt.oneline)"
echo "PROV prompt sha256=$(sha256sum /home/andryo/d500x-20261115/prompt.oneline | cut -d' ' -f1)"
echo "PROV shim md5=$(md5sum $HP | cut -d' ' -f1)"
echo "PROV c7run-r4 md5=$(md5sum $C7 | cut -d' ' -f1)"
echo "PROV c7run-orig md5=$(md5sum /home/andryo/c7flipab/c7run.py | cut -d' ' -f1)"

smi_vram() { $SMI --showmeminfo vram --json 2>/dev/null | /usr/bin/python3 -c 'import json,sys; print(int(json.load(sys.stdin)["card0"]["VRAM Total Used Memory (B)"]))' 2>/dev/null; }
clock_read() {
  $SMI --showclocks 2>&1 | grep -aE "clock level|WARNING"
  $SMI --showperf 2>&1 | grep -aE "Performance Level|WARNING"
}
kfd_wait() { for _w in $(seq 1 45); do fuser /dev/kfd >/dev/null 2>&1 || break; sleep 2; done; }

# samval-first (the run-2 pattern: validate the census reader against a
# known-nonzero baseline — hold 2 GiB on GPU0 and confirm the smi reader
# sees it — before any leg uses the reader)
echo "SAMPLER-VAL-START $(date -u +%FT%TZ)"
B0=$(smi_vram)
echo "BASELINE vram0B=$B0"
env HIP_VISIBLE_DEVICES=0 HCC_AMDGPU_TARGET=gfx1201 $PY - > $O/sampler-val.log 2>&1 <<'EOF' &
import time
import mlx.core as mx
a = mx.ones((512*1024*1024,))   # 2 GiB fp32 on GPU0
mx.eval(a)
print("HOLD-START", flush=True)
time.sleep(30)
print("HOLD-END", flush=True)
EOF
VALPID=$!
sleep 15
V1=$(smi_vram)
DELTA=$(( V1 - B0 ))
echo "SAMPLER-VAL baselineB=$B0 heldB=$V1 deltaB=$DELTA"
if [ $DELTA -lt 1500000000 ]; then echo "SAMPLER-VAL-FAIL (delta < 1.5 GB)"; fi
wait $VALPID 2>/dev/null
kfd_wait

# shim sanity: the known-nonzero baseline. 2 GiB D2H readback (21 chunks:
# 20x100 MB + 48 MB tail, each on a fresh stream — the run-515 no-destroy
# bounded leak), then a re-read eval (the dirty flush: 21 H2D chunks the
# same way).
echo "SHIM-SANITY-START $(date -u +%FT%TZ)"
env HIP_VISIBLE_DEVICES=0 HCC_AMDGPU_TARGET=gfx1201 LD_PRELOAD=$HP MLX_HOSTPROBE=1 MLX_HOSTPROBE_LOG=$O/sanity.host $PY - > $O/sanity.log 2>&1 <<'EOF'
import numpy as np
import mlx.core as mx
a = mx.ones((512*1024*1024,))
mx.eval(a)
b = np.asarray(a)                    # D2H readback -> host_shadow, mark dirty
print("D2H-DONE bytes=%d" % b.nbytes, flush=True)
c = a + 1                           # re-read -> next get_command_encoder flushes H2D
mx.eval(c)
print("EVAL-DONE", flush=True)
EOF
echo "SHIM-SANITY log lines=$(wc -l < $O/sanity.host 2>/dev/null)"
grep -aFc "hipMemcpyAsync|H2D|" $O/sanity.host 2>/dev/null | sed "s/^/SHIM-SANITY h2d_async_count=/"
grep -aFc "hipMemcpyAsync|D2H|" $O/sanity.host 2>/dev/null | sed "s/^/SHIM-SANITY d2h_async_count=/"
grep -aFc "hipStreamSynchronize|" $O/sanity.host 2>/dev/null | sed "s/^/SHIM-SANITY sync_count=/"
grep -aFc "hipStreamCreate|" $O/sanity.host 2>/dev/null | sed "s/^/SHIM-SANITY streamcreate_count=/"
grep -aFc "hipHostMalloc|" $O/sanity.host 2>/dev/null | sed "s/^/SHIM-SANITY hostmalloc_count=/"
kfd_wait

run_leg() {  # $1=tag $2=timeout_s $3=maxtok rest=env assignments only
  local tag=$1 to=$2 maxtok=$3; shift 3
  echo "LEG-START $tag $(date -u +%FT%TZ)"
  echo "VRAM-START $tag $(smi_vram)"
  ( end=$((SECONDS+$to))
    while [ $SECONDS -lt $end ]; do
      clock_read | sed "s/^/CLK-$(date -u +%T)-$tag /"
      echo "VRAM-$(date -u +%T)-$tag $(smi_vram)"
      sleep 15
    done ) > $O/$tag.clock 2>&1 &
  local ck=$!
  ( cd /home/andryo/c7flipab && env -u MLX_ROCM_RELEASE_SHADOW "$@" timeout $to $PY $C7 --tag $tag --outdir $O --maxtok $maxtok > $O/$tag.log 2>&1 )
  local rc=$?
  kill $ck 2>/dev/null; wait $ck 2>/dev/null
  kfd_wait
  echo "VRAM-POST $tag $(smi_vram)"
  echo "LEG-DONE $tag rc=$rc $(date -u +%FT%TZ)"
  return 0
}

# --- SANITY legs: the shim-neutrality pair (maxtok=2, the t3621 M2 class;
# t3621 reference: 1641.9 ms p50, wheel cdb74a5794)
run_leg CAL-A 1500 2 HIP_VISIBLE_DEVICES=0 HCC_AMDGPU_TARGET=gfx1201 MLX_KQFILE_MMQ_M1=1
run_leg CAL-B 1500 2 HIP_VISIBLE_DEVICES=0 HCC_AMDGPU_TARGET=gfx1201 MLX_KQFILE_MMQ_M1=1 LD_PRELOAD=$HP MLX_HOSTPROBE=1 MLX_HOSTPROBE_LOG=$O/cal-b.host C7R4_BOUNDARY_LOG=$O/cal-b.bnd
MA=$(grep -a "MD5 first100=" $O/CAL-A.log | head -1 | sed "s/.*first100=//")
MB=$(grep -a "MD5 first100=" $O/CAL-B.log | head -1 | sed "s/.*first100=//")
echo "NEUTRALITY calA=$MA calB=$MB"
[ "$MA" = "$MB" ] && echo "NEUTRALITY-PASS" || echo "NEUTRALITY-FAIL"
grep -ac "hipMemcpy" $O/cal-b.host 2>/dev/null | sed "s/^/CALB host-log lines-mc=/"

# --- L1: stock M64 (the gate class)
run_leg L1-M64-STOCK 2700 64 HIP_VISIBLE_DEVICES=0 HCC_AMDGPU_TARGET=gfx1201 MLX_KQFILE_MMQ_M1=1 LD_PRELOAD=$HP MLX_HOSTPROBE=1 MLX_HOSTPROBE_LOG=$O/l1.host C7R4_BOUNDARY_LOG=$O/l1.bnd
grep -a "MD5 first100=" $O/L1-M64-STOCK.log | head -1 | sed "s/^/L1-MD5 /"
L1M=$(grep -a "MD5 first100=" $O/L1-M64-STOCK.log | head -1 | sed "s/.*first100=//")
echo "L1-GATE want=387b252b got=${L1M:0:8} $([ "${L1M:0:8}" = "387b252b" ] && echo PASS || echo FAIL)"
grep -a "MS-STEP" $O/L1-M64-STOCK.log | head -1

# --- L2: stock M128 (WARMUP=100 convention; steady = steps >= 100; the
# depth-scaled timeout: 128 steps x (4.1-6.9 s class) + prefill + load)
run_leg L2-M128-STOCK 4500 128 HIP_VISIBLE_DEVICES=0 HCC_AMDGPU_TARGET=gfx1201 MLX_KQFILE_MMQ_M1=1 LD_PRELOAD=$HP MLX_HOSTPROBE=1 MLX_HOSTPROBE_LOG=$O/l2.host C7R4_BOUNDARY_LOG=$O/l2.bnd
grep -a "MD5 first100=" $O/L2-M128-STOCK.log | head -1 | sed "s/^/L2-MD5 /"
L2M=$(grep -a "MD5 first100=" $O/L2-M128-STOCK.log | head -1 | sed "s/.*first100=//")
echo "L2-GATE want=23558e8f got=${L2M:0:8} $([ "${L2M:0:8}" = "23558e8f" ] && echo PASS || echo FAIL)"
grep -a "MS-STEP" $O/L2-M128-STOCK.log | head -1

# --- L3: shadow M64 (the RELEASE_SHADOW lever; rc=139 tail segfault = the
# expected named defect — the MD5 line is what the gate reads)
run_leg L3-M64-SHADOW 2700 64 HIP_VISIBLE_DEVICES=0 HCC_AMDGPU_TARGET=gfx1201 MLX_KQFILE_MMQ_M1=1 MLX_ROCM_RELEASE_SHADOW=1 LD_PRELOAD=$HP MLX_HOSTPROBE=1 MLX_HOSTPROBE_LOG=$O/l3.host C7R4_BOUNDARY_LOG=$O/l3.bnd
grep -a "MD5 first100=" $O/L3-M64-SHADOW.log | head -1 | sed "s/^/L3-MD5 /"
L3M=$(grep -a "MD5 first100=" $O/L3-M64-SHADOW.log | head -1 | sed "s/.*first100=//")
echo "L3-GATE want=387b252b got=${L3M:0:8} $([ "${L3M:0:8}" = "387b252b" ] && echo PASS || echo FAIL-DIVERGENCE)"
grep -a "MS-STEP" $O/L3-M64-SHADOW.log | head -1

echo "S52R4-END $(date -u +%FT%TZ)"
echo "PROV-POST venv-ar lib md5=$(md5sum $LIB | cut -d' ' -f1)"
echo "BOX-POST kfd=$(fuser /dev/kfd 2>/dev/null || echo empty) vram=$(smi_vram) orphans=$(pgrep -f c7run-r4 | wc -l)"
flock -u 9
echo "S52R4-LOCK-RELEASED $(date -u +%FT%TZ)"
