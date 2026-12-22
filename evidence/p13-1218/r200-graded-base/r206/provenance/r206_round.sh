#!/bin/bash
set -u
head=8da4e4d5c6131bcec68f53a091fa60c144f7e5c6
lane=/var/tmp/r200-lane
root=/var/tmp/r206-dump-8da4e4d5
if test -e "$root"; then echo "dump_root_exists=$root" > /var/tmp/r206-round-provenance.env; exit 6; fi
round_start_epoch=$(date +%s)
round_start=$(date -u +%Y-%m-%dT%H:%M:%SZ)
deadline_epoch=$((round_start_epoch+360))
deadline_iso=$(date -u -d "@$deadline_epoch" +%Y-%m-%dT%H:%M:%SZ)
temp=/var/tmp/r206-full-build
scratch=/var/tmp/r206-full-tmp
mkdir -p "$scratch"
printf 'start_iso=%s\nsource_head=%s\nbuild_temp=%s\nscratch=%s\nround_box_s=360\ndeadline_iso=%s\nprobe_rc=0\nprobe_log=/var/tmp/r206-probe.log\ncommand=setup.py build_ext --inplace --build-temp %s with CMAKE_ARGS=-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_PREFIX_PATH=/opt/rocm -Drocwmma_DIR=/opt/rocm/lib/cmake/rocwmma\n' "$round_start" "$head" "$temp" "$scratch" "$deadline_iso" "$temp" > /var/tmp/r206-round-session.env
cd "$lane" || exit 5
remaining=$((deadline_epoch-$(date +%s)))
if test "$remaining" -le 1; then echo 'round_deadline_before_build' > /var/tmp/r206-round-provenance.env; exit 4; fi
env TMPDIR="$scratch" TMP="$scratch" CMAKE_ARGS='-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_PREFIX_PATH=/opt/rocm -Drocwmma_DIR=/opt/rocm/lib/cmake/rocwmma' timeout "$remaining" /home/operator/.venvs/mlx-rocm-p13/bin/python setup.py build_ext --inplace --build-temp "$temp" > /var/tmp/r206-full.log 2>&1
build_rc=$?
build_done=$(date -u +%Y-%m-%dT%H:%M:%SZ)
build_done_epoch=$(date +%s)
md5=NOT_PRODUCED
if test "$build_rc" -eq 0 && test -f "$lane/python/mlx/lib/libmlx.so"; then
  md5=$(md5sum "$lane/python/mlx/lib/libmlx.so")
  md5=${md5%% *}
fi
printf 'start_iso=%s\ndone_iso=%s\nelapsed_s=%s\nbuild_rc=%s\nsource_head=%s\nlibmlx_so_md5=%s\nbuild_temp=%s\nscratch=%s\nprobe_rc=0\nprobe_log=/var/tmp/r206-probe.log\nfull_log=/var/tmp/r206-full.log\n' "$round_start" "$build_done" "$((build_done_epoch-round_start_epoch))" "$build_rc" "$head" "$md5" "$temp" "$scratch" > /var/tmp/r206-full-provenance.env
if test "$build_rc" -ne 0; then
  cp /var/tmp/r206-full-provenance.env /var/tmp/r206-round-provenance.env
  exit "$build_rc"
fi
mkdir -p "$root/results" "$root/logs"
dump_start=$(date -u +%Y-%m-%dT%H:%M:%SZ)
dump_start_epoch=$(date +%s)
timeout 90 flock -n /home/operator/gpu.lock.1 env -u MLX_ROCM_DEQUANT_F32_PIN HOME=/var/tmp TMPDIR=/var/tmp XDG_CACHE_HOME=/var/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ROCR_VISIBLE_DEVICES=0 R179_REPO="$lane" R179_EXPECTED_SO_MD5="$md5" R179_OUTPUT_REFERENCE=/var/tmp/r184a-lane/evidence/p13-1218/r179-20261222/reference/graded-phi4-unprofiled.json R179_LABEL=dump PYTHONPATH="$lane/python:/home/operator/.venvs/mlx-rocm-p13/lib/python3.14/site-packages" MLX_ROCM_QMM_PATH_TRACE=1 MLX_ROCM_RETILE_ATTENTION=0 R179_FLAG_ON=0 MLX_ROCM_CHUNKED_REDUCTION=1 /home/operator/.venvs/mlx-rocm-p13/bin/python /var/tmp/r206_probe.py /home/operator/models/Phi-4-mini-instruct-q8full "$root/results/dump.json" > "$root/logs/dump.log" 2>&1
dump_rc=$?
dump_done=$(date -u +%Y-%m-%dT%H:%M:%SZ)
dump_done_epoch=$(date +%s)
printf 'start_iso=%s\ndone_iso=%s\nelapsed_s=%s\nrc=%s\nchunked_reduction=1\npin=UNSET\nwheel_md5=%s\n' "$dump_start" "$dump_done" "$((dump_done_epoch-dump_start_epoch))" "$dump_rc" "$md5" > "$root/results/session.env"
printf 'round_start_iso=%s\nround_done_iso=%s\nround_elapsed_s=%s\nbuild_start_iso=%s\nbuild_done_iso=%s\nbuild_elapsed_s=%s\nbuild_rc=%s\nlibmlx_so_md5=%s\ndump_start_iso=%s\ndump_done_iso=%s\ndump_elapsed_s=%s\ndump_rc=%s\ncard_auto=0\ntimed_legs=0\nfull_log=/var/tmp/r206-full.log\ndump_log=%s/logs/dump.log\n' "$round_start" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$((dump_done_epoch-round_start_epoch))" "$round_start" "$build_done" "$((build_done_epoch-round_start_epoch))" "$build_rc" "$md5" "$dump_start" "$dump_done" "$((dump_done_epoch-dump_start_epoch))" "$dump_rc" "$root" > /var/tmp/r206-round-provenance.env
exit "$dump_rc"
