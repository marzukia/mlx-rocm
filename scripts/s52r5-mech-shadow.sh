#!/bin/bash
# S5-2 run 5: mechanism census (diagnostic, not the gate session).
# venv-ar (cdb74a5794) stock M64 + the extended hostprobe (per-stream
# state census at each hipDeviceSynchronize).
set -u
O=/home/guest/s52r5
mkdir -p $O
PY=/home/guest/venv-ar/bin/python
C7=/home/guest/c7flipab/c7run-r4.py
exec 9>/home/guest/gpu.lock
flock -w 60 9 || { echo "MECH-LOCK-FAIL $(date -u +%FT%TZ)"; exit 1; }
fuser /dev/kfd 2>/dev/null && { echo "MECH-KFD-BUSY $(date -u +%FT%TZ)"; exit 1; }
echo "MECH-START $(date -u +%FT%TZ)"
( cd /home/guest/c7flipab && env -u MLX_ROCM_RELEASE_SHADOW HIP_VISIBLE_DEVICES=0 HCC_AMDGPU_TARGET=gfx1201 MLX_KQFILE_MMQ_M1=1 MLX_ROCM_RELEASE_SHADOW=1 LD_PRELOAD=/home/guest/s52r5/hostprobe-r5.so MLX_HOSTPROBE=1 MLX_HOSTPROBE_LOG=$O/mech.shadow.host timeout 1500 $PY $C7 --tag MECH-SHADOW-M64 --outdir $O --maxtok 64 > $O/mech.shadow.log 2>&1 )
echo "MECH-RC=$?"
echo "MECH-END $(date -u +%FT%TZ)"
