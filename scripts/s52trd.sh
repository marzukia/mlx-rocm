#!/bin/bash
# S5-2 RUN 3 STEP 1: the mmq M=1 depth-growth trace session. ONE detached
# flock-held GPU session (the s52f.sh pattern; a wall kill must never
# cost data). The S4(1) SDK-injected rocprof (1.1.0 build
# /home/andryo/rcp/new724; the 1.3.2 tool of record is NO-TRACE on this
# box) over the C1-only record vehicle (venv-s51b1, lib e377b26f;
# ledgered pre/post). Env = the exact C1 config (MLX_KQFILE_MMQ_M1=1,
# MLX_KQUANT_FILE_MR/MLX_MMQ_J unset) + RELEASE_SHADOW=1 (the standard
# arm; the S5-1/S5-2 release arm). Two depth legs: M64 (the gate class)
# then M128 (depth-scaled timeout + silence threshold per the S4(2)
# first-fire lesson: 2.71 s/step -> 4.1-6.5 s/step growth). samval-first
# (the run-2 pattern: sample the actual GPU VRAM the census uses, NOT
# /proc/meminfo) + the 2-call trace smoke (S4(1) gotcha) before any
# real leg. Per-leg: 15 s --showclocks + --showperf cadence (the
# run-1 pattern; NOT --showclockinf, the named silent-failure flag),
# start/post VRAM census, DONE-STATS + md5, provenance. The tps from
# this session is the PROFILED class (secondary; the S4(1)/run-1/run-2
# unprofiled numbers remain the tps record).
set -uo pipefail
O=/home/andryo/s52/trd3
TCWD=$O
SO=/home/andryo/rcp/new724/tree/opt/rocm-7.2.4/lib/rocprofiler-sdk/librocprofiler-sdk-tool.so
SMI=/opt/rocm/bin/rocm-smi
PY=/home/andryo/venv-s51b1/bin/python
LIB=/home/andryo/venv-s51b1/lib/python3.14/site-packages/mlx/lib/libmlx.so
mkdir -p $O $TCWD
exec 9>/home/andryo/gpu.lock
flock -w 300 9 || { echo "S52G-LOCK-FAIL $(date -u +%FT%TZ)"; exit 1; }
echo "S52G-START $(date -u +%FT%TZ)"
fuser /dev/kfd 2>/dev/null && { echo "S52G-KFD-BUSY-ABORT $(date -u +%FT%TZ)"; flock -u 9; exit 1; }

echo "PROV s51b1-lib md5=$(md5sum $LIB | cut -d' ' -f1)"
echo "PROV s51b1-wheel dist-info=$(ls /home/andryo/venv-s51b1/lib/python3.14/site-packages/ | grep -a 'mlx-0.32.3' | head -1)"
echo "PROV model sha256=$(sha256sum /home/andryo/models/Qwen3.8-27B-Q2_K-plain.gguf | cut -d' ' -f1)"
echo "PROV prompt sha256=$(sha256sum /home/andryo/d500x-20261115/prompt.oneline | cut -d' ' -f1)"

smi_vram() { $SMI --showmeminfo vram --json 2>/dev/null | /usr/bin/python3 -c 'import json,sys; print(int(json.load(sys.stdin)["card0"]["VRAM Total Used Memory (B)"]))' 2>/dev/null; }
clock_read() {
  $SMI --showclocks 2>&1 | grep -aE "clock level|WARNING"
  $SMI --showperf 2>&1 | grep -aE "Performance Level|WARNING"
}
kfd_wait() { for _w in $(seq 1 45); do fuser /dev/kfd >/dev/null 2>&1 || break; sleep 2; done; }

B0=$(smi_vram)
echo "BASELINE vram0B=$B0"
echo "CLOCK-PRE-ALL:"; clock_read | sed "s/^/  /"

# --- samval (known-nonzero baseline; the run-2 pattern: the GPU VRAM the
# census uses, not /proc/meminfo)
echo "SAMPLER-VAL-START $(date -u +%FT%TZ)"
env HIP_VISIBLE_DEVICES=0 HCC_AMDGPU_TARGET=gfx1201 $PY - > $O/sampler-val.log 2>&1 <<'EOF' &
import time
import mlx.core as mx
a = mx.ones((512*1024*1024,))   # 2 GiB fp32 on GPU0
mx.eval(a)
print("HOLD-START", flush=True)
time.sleep(45)
print("HOLD-END", flush=True)
EOF
VALPID=$!
sleep 25
V1=$(smi_vram); sleep 4; V2=$(smi_vram); sleep 4; V3=$(smi_vram)
wait $VALPID
echo "SAMPLER-VAL baseline=$B0 v1=${V1:-NA} v2=${V2:-NA} v3=${V3:-NA}"
if [ "${V1:-0}" -gt $((B0 + 1073741824)) ] && [ "${V2:-0}" -gt $((B0 + 1073741824)) ] && [ "${V3:-0}" -gt $((B0 + 1073741824)) ]; then
  echo "SAMPLER-VAL-PASS"
else
  echo "SAMPLER-VAL-FAIL"
fi
kfd_wait

# --- 2-call trace smoke (the S4(1) infra gotcha binds)
echo "SMOKE-START $(date -u +%FT%TZ)"
cd $TCWD
timeout 300 env -u MLX_KQUANT_FILE_MR -u MLX_MMQ_J \
  MLX_KQFILE_MMQ_M1=1 MLX_ROCM_RELEASE_SHADOW=1 \
  HIP_VISIBLE_DEVICES=0 HCC_AMDGPU_TARGET=gfx1201 \
  LD_LIBRARY_PATH=/home/andryo/rcp/new724/tree/opt/rocm-7.2.4/lib:/home/andryo/t2246/libs \
  LD_PRELOAD=$SO ROCPROFILER_LIBRARY_CTOR=1 ROCPROF_KERNEL_TRACE=1 ROCPROF_OUTPUT_FORMAT=csv \
  $PY /home/andryo/s52/s52trd-smoke.py > $O/smoke.log 2>&1
echo "SMOKE-rc=$?"
SMCSV=$(ls -t $TCWD/marzuki-neon/*_kernel_trace.csv 2>/dev/null | head -1)
/usr/bin/python3 - "$SMCSV" <<'PYEOF' 2>&1 | sed "s/^/SMOKE-CHECK /"
import csv, sys
f = sys.argv[1]
nrows = 0
npos = 0
smin = None
smax = None
with open(f) as fh:
    r = csv.reader(fh)
    hdr = next(r)
    i_s = hdr.index("Start_Timestamp"); i_e = hdr.index("End_Timestamp")
    for row in r:
        if row[0] != "KERNEL_DISPATCH":
            continue
        s = float(row[i_s]) / 1e9
        e = float(row[i_e]) / 1e9
        nrows += 1
        if e > s:
            npos += 1
        smin = s if smin is None or s < smin else smin
        smax = e if smax is None or e > smax else smax
print("rows=%d dur_positive=%d smin=%.3f smax=%.3f" % (nrows, npos, smin or -1, smax or -1))
PYEOF
# domain check: print the harness's monotonic window so the CSV's
# CLOCK_MONOTONIC start domain can be verified against it
sed -n 's/^SMOKE-CALL0 //p; s/^SMOKE-CALL1 //p' $O/smoke.log | head -2 | sed 's/^/  SMOKEWIN /'
echo "SMOKE-END $(date -u +%FT%TZ)"
kfd_wait

run_leg() {
  local TAG=$1 MAXTOK=$2 TO=$3
  echo "LEG-START $TAG maxtok=$MAXTOK $(date -u +%FT%TZ)"
  echo "CENSUS $TAG START vram0B=$(smi_vram)"
  echo "CENSUS $TAG START:"; clock_read | sed "s/^/  /"
  ( while :; do echo "$(date -u +%s)"; clock_read 2>/dev/null; echo "---"; sleep 15; done ) > $O/$TAG.clk15.log 2>&1 &
  local cpid=$!
  cd $TCWD
  timeout $TO env -u MLX_KQUANT_FILE_MR -u MLX_MMQ_J \
    MLX_KQFILE_MMQ_M1=1 MLX_ROCM_RELEASE_SHADOW=1 \
    HIP_VISIBLE_DEVICES=0 HCC_AMDGPU_TARGET=gfx1201 \
    LD_LIBRARY_PATH=/home/andryo/rcp/new724/tree/opt/rocm-7.2.4/lib:/home/andryo/t2246/libs \
    LD_PRELOAD=$SO ROCPROFILER_LIBRARY_CTOR=1 ROCPROF_KERNEL_TRACE=1 ROCPROF_OUTPUT_FORMAT=csv \
    $PY /home/andryo/s52/s52trd.py $TAG $MAXTOK $O > $O/$TAG.log 2>&1 &
  local tpid=$!
  sleep 30
  local pypid
  pypid=$(pgrep -f "s52trd.py $TAG " | head -1)
  if [ -n "${pypid:-}" ] && [ -r "/proc/$pypid/environ" ]; then
    tr '\0' '\n' < "/proc/$pypid/environ" | grep -aE "^MLX_|^HCC_|^HIP_" | sed "s/^/  ENVCHK $TAG /"
  else
    echo "  ENVCHK-FAIL $TAG (no readable pid)"
  fi
  wait $tpid
  local rc=$?
  kill $cpid 2>/dev/null; wait $cpid 2>/dev/null
  echo "LEG-rc=$rc $TAG $(date -u +%FT%TZ)"
  echo "CENSUS $TAG POST vram0B=$(smi_vram)"
  echo "CENSUS $TAG POST:"; clock_read | sed "s/^/  /"
  grep -a "DONE-STATS" $O/$TAG.log | tail -1 | sed "s/^/  /"
  grep -a "cfgq2k" $O/$TAG.log | head -1 | sed "s/^/  /"
  local CSV
  CSV=$(ls -t $TCWD/marzuki-neon/*_kernel_trace.csv 2>/dev/null | head -1)
  echo "LEG-CSV $TAG ${CSV:-NONE} rows=$( [ -n "${CSV:-}" ] && wc -l < "$CSV" || echo 0)"
  kfd_wait
}

run_leg TRD3-M64 64 2400
echo "PRE-M128 vram0B=$(smi_vram)"
fuser /dev/kfd 2>/dev/null && echo "HYGIENE-STILL-BUSY-PRE-M128 $(date -u +%FT%TZ)"
run_leg TRD3-M128 128 5400

echo "PROV-POST s51b1-lib md5=$(md5sum $LIB | cut -d' ' -f1)"
fuser /dev/kfd 2>/dev/null && echo "POST-ALL-KFD-BUSY"
echo "FINAL vram0B=$(smi_vram)"
flock -u 9
echo "S52G-END $(date -u +%FT%TZ)"
