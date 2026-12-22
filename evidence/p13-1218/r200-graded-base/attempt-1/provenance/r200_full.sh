#!/bin/bash
set -u
start=$(date -u +%Y-%m-%dT%H:%M:%SZ)
start_epoch=$(date +%s)
deadline=$(date -u -d '2026-12-22T20:48:00Z' +%s)
remaining=$((deadline-start_epoch))
if test "$remaining" -le 0; then
  echo 'deadline_reached' > /var/tmp/r200-full-provenance.env
  exit 4
fi
box=$remaining
if test "$box" -gt 360; then box=360; fi
temp=/var/tmp/r200-full-build
scratch=/var/tmp/r200-full-tmp
mkdir -p "$scratch"
printf 'start_iso=%s\nsource_head=4a33efbdcdb9653f6f870b8ea6bfd0d03f8756ac\nbuild_temp=%s\nscratch=%s\ndeadline_iso=2026-12-22T20:48:00Z\nbuild_box_s=%s\nprobe_rc=0\nprobe_log=/var/tmp/r200-probe.log\ncommand=setup.py build_ext --inplace --build-temp %s with CMAKE_ARGS=-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_PREFIX_PATH=/opt/rocm -Drocwmma_DIR=/opt/rocm/lib/cmake/rocwmma\n' "$start" "$temp" "$scratch" "$box" "$temp" > /var/tmp/r200-full-session.env
cd /var/tmp/r200-lane || exit 5
env TMPDIR="$scratch" TMP="$scratch" CMAKE_ARGS='-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_PREFIX_PATH=/opt/rocm -Drocwmma_DIR=/opt/rocm/lib/cmake/rocwmma' timeout "$box" /home/operator/.venvs/mlx-rocm-p13/bin/python setup.py build_ext --inplace --build-temp "$temp" > /var/tmp/r200-full.log 2>&1
rc=$?
done=$(date -u +%Y-%m-%dT%H:%M:%SZ)
done_epoch=$(date +%s)
md5=NOT_PRODUCED
if test -f /var/tmp/r200-lane/python/mlx/lib/libmlx.so; then
  md5=$(md5sum /var/tmp/r200-lane/python/mlx/lib/libmlx.so)
  md5=${md5%% *}
fi
printf 'start_iso=%s\ndone_iso=%s\nelapsed_s=%s\nbuild_rc=%s\nsource_head=4a33efbdcdb9653f6f870b8ea6bfd0d03f8756ac\nlibmlx_so_md5=%s\nbuild_temp=%s\nscratch=%s\nprobe_rc=0\nprobe_log=/var/tmp/r200-probe.log\nfull_log=/var/tmp/r200-full.log\n' "$start" "$done" "$((done_epoch-start_epoch))" "$rc" "$md5" "$temp" "$scratch" > /var/tmp/r200-full-provenance.env
exit "$rc"
