#!/bin/bash
set -u
head=a0ca09a9f4d41d98d02c93fafe4453e0fe95e652
lane=/var/tmp/r200-lane
round_start_epoch=$(date +%s)
round_start=$(date -u +%Y-%m-%dT%H:%M:%SZ)
deadline_epoch=$((round_start_epoch+360))
deadline_iso=$(date -u -d "@$deadline_epoch" +%Y-%m-%dT%H:%M:%SZ)
temp=/var/tmp/r204-full-build
scratch=/var/tmp/r204-full-tmp
root=/var/tmp/r204-screen-a0ca09a9
mkdir -p "$scratch"
printf 'start_iso=%s\nsource_head=%s\nbuild_temp=%s\nscratch=%s\nround_box_s=360\ndeadline_iso=%s\nprobe_rc=0\nprobe_log=/var/tmp/r204-probe-existing.log\ncommand=setup.py build_ext --inplace --build-temp %s with CMAKE_ARGS=-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_PREFIX_PATH=/opt/rocm -Drocwmma_DIR=/opt/rocm/lib/cmake/rocwmma\n' "$round_start" "$head" "$temp" "$scratch" "$deadline_iso" "$temp" > /var/tmp/r204-round-session.env
cd "$lane" || exit 5
remaining=$((deadline_epoch-$(date +%s)))
if test "$remaining" -le 1; then echo 'round_deadline_before_build' > /var/tmp/r204-round-provenance.env; exit 4; fi
env TMPDIR="$scratch" TMP="$scratch" CMAKE_ARGS='-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_PREFIX_PATH=/opt/rocm -Drocwmma_DIR=/opt/rocm/lib/cmake/rocwmma' timeout "$remaining" /home/operator/.venvs/mlx-rocm-p13/bin/python setup.py build_ext --inplace --build-temp "$temp" > /var/tmp/r204-full.log 2>&1
build_rc=$?
build_done=$(date -u +%Y-%m-%dT%H:%M:%SZ)
build_done_epoch=$(date +%s)
md5=NOT_PRODUCED
if test "$build_rc" -eq 0 && test -f "$lane/python/mlx/lib/libmlx.so"; then
  md5=$(md5sum "$lane/python/mlx/lib/libmlx.so")
  md5=${md5%% *}
fi
printf 'start_iso=%s\ndone_iso=%s\nelapsed_s=%s\nbuild_rc=%s\nsource_head=%s\nlibmlx_so_md5=%s\nbuild_temp=%s\nscratch=%s\nprobe_rc=0\nprobe_log=/var/tmp/r204-probe-existing.log\nfull_log=/var/tmp/r204-full.log\n' "$round_start" "$build_done" "$((build_done_epoch-round_start_epoch))" "$build_rc" "$head" "$md5" "$temp" "$scratch" > /var/tmp/r204-full-provenance.env
if test "$build_rc" -ne 0; then
  cp /var/tmp/r204-full-provenance.env /var/tmp/r204-round-provenance.env
  exit "$build_rc"
fi
if test -e "$root"; then echo "screen_root_exists=$root" > /var/tmp/r204-round-provenance.env; exit 6; fi
screen_start=$(date -u +%Y-%m-%dT%H:%M:%SZ)
screen_start_epoch=$(date +%s)
remaining=$((deadline_epoch-$(date +%s)))
if test "$remaining" -le 1; then echo 'round_deadline_before_screen' > /var/tmp/r204-round-provenance.env; exit 7; fi
cd "$lane" || exit 8
env R200_CARD_AUTO=0 R198_CHUNKED_ROOT="$root" R198_CHUNKED_WHEEL="$md5" R198_CHUNKED_RECORD_HEAD="$head" R198_CHUNKED_LANE="$lane" R198_CHUNKED_PROBE="$lane/evidence/p13-1218/r200-graded-base/scripts/r200_probe.py" R198_CHUNKED_BOARD="$lane/evidence/p13-1218/r200-graded-base/scripts/r200_board.py" R198_CHUNKED_CAP_S=150 R198_CHUNKED_ARM_CAP_S=30 timeout "$remaining" /home/operator/.venvs/mlx-rocm-p13/bin/python evidence/p13-1218/r200-graded-base/scripts/r200_driver.py > /var/tmp/r204-screen.log 2>&1
screen_rc=$?
screen_done=$(date -u +%Y-%m-%dT%H:%M:%SZ)
screen_done_epoch=$(date +%s)
round_done_epoch=$(date +%s)
printf 'round_start_iso=%s\nround_done_iso=%s\nround_elapsed_s=%s\nbuild_start_iso=%s\nbuild_done_iso=%s\nbuild_elapsed_s=%s\nbuild_rc=%s\nlibmlx_so_md5=%s\nscreen_start_iso=%s\nscreen_done_iso=%s\nscreen_elapsed_s=%s\nscreen_rc=%s\ncard_auto=0\nfull_log=/var/tmp/r204-full.log\nscreen_log=/var/tmp/r204-screen.log\n' "$round_start" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$((round_done_epoch-round_start_epoch))" "$round_start" "$build_done" "$((build_done_epoch-round_start_epoch))" "$build_rc" "$md5" "$screen_start" "$screen_done" "$((screen_done_epoch-screen_start_epoch))" "$screen_rc" > /var/tmp/r204-round-provenance.env
exit "$screen_rc"
