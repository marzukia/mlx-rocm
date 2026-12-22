#!/bin/bash
set -u
head=bad1cb18e140a53240fa9e5462a71642647c3a96
lane=/var/tmp/r200-lane
durable=/home/operator/mlx-rocm/evidence/r209-1218
control_root=/var/tmp/r209-control-bad1cb18
candidate_root=/var/tmp/r209-candidate-bad1cb18
for path in "$durable/libmlx.so" "$control_root" "$candidate_root"; do
  if test -e "$path"; then echo "r209_path_exists=$path" > /var/tmp/r209-round-provenance.env; exit 6; fi
done
round_start_epoch=$(date +%s)
round_start=$(date -u +%Y-%m-%dT%H:%M:%SZ)
deadline_epoch=$((round_start_epoch+360))
deadline_iso=$(date -u -d "@$deadline_epoch" +%Y-%m-%dT%H:%M:%SZ)
temp=/var/tmp/r209-full-guard-build
scratch=/var/tmp/r209-full-guard-tmp
mkdir -p "$scratch"
printf 'start_iso=%s\nsource_head=%s\nbuild_temp=%s\nscratch=%s\nround_box_s=360\ndeadline_iso=%s\nprobe_rc=0\nprobe_log=/var/tmp/r209-probe-guard-warm.log\ncommand=setup.py build_ext --inplace --build-temp %s with CMAKE_ARGS=-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_PREFIX_PATH=/opt/rocm -Drocwmma_DIR=/opt/rocm/lib/cmake/rocwmma\n' "$round_start" "$head" "$temp" "$scratch" "$deadline_iso" "$temp" > /var/tmp/r209-round-session.env
cd "$lane" || exit 5
remaining=$((deadline_epoch-$(date +%s)))
if test "$remaining" -le 1; then echo 'round_deadline_before_build' > /var/tmp/r209-round-provenance.env; exit 4; fi
env TMPDIR="$scratch" TMP="$scratch" CMAKE_ARGS='-DMLX_BUILD_ROCM=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_PREFIX_PATH=/opt/rocm -Drocwmma_DIR=/opt/rocm/lib/cmake/rocwmma' timeout "$remaining" /home/operator/.venvs/mlx-rocm-p13/bin/python setup.py build_ext --inplace --build-temp "$temp" > /var/tmp/r209-full.log 2>&1
build_rc=$?
build_done=$(date -u +%Y-%m-%dT%H:%M:%SZ)
build_done_epoch=$(date +%s)
md5=NOT_PRODUCED
if test "$build_rc" -eq 0 && test -f "$lane/python/mlx/lib/libmlx.so"; then
  md5=$(md5sum "$lane/python/mlx/lib/libmlx.so")
  md5=${md5%% *}
fi
printf 'start_iso=%s\ndone_iso=%s\nelapsed_s=%s\nbuild_rc=%s\nsource_head=%s\nlibmlx_so_md5=%s\nbuild_temp=%s\nscratch=%s\nprobe_rc=0\nprobe_log=/var/tmp/r209-probe-guard-warm.log\nfull_log=/var/tmp/r209-full.log\n' "$round_start" "$build_done" "$((build_done_epoch-round_start_epoch))" "$build_rc" "$head" "$md5" "$temp" "$scratch" > /var/tmp/r209-full-provenance.env
if test "$build_rc" -ne 0; then
  cp /var/tmp/r209-full-provenance.env /var/tmp/r209-round-provenance.env
  exit "$build_rc"
fi
mkdir -p "$durable"
cp "$lane/python/mlx/lib/libmlx.so" "$durable/libmlx.so"
durable_md5=$(md5sum "$durable/libmlx.so")
durable_md5=${durable_md5%% *}
if test "$durable_md5" != "$md5"; then echo "durable_md5_mismatch=$durable_md5" > /var/tmp/r209-round-provenance.env; exit 9; fi
printf '%s  %s\n' "$md5" "$durable/libmlx.so" > "$durable/libmlx.so.md5"
run_arm() {
  label=$1
  flag=$2
  root=/var/tmp/r209-$label-bad1cb18
  mkdir -p "$root/results" "$root/logs"
  start=$(date +%s)
  start_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  flag_args=(-u MLX_ROCM_CHUNKED_REDUCTION)
  if test "$flag" = 1; then flag_args=(MLX_ROCM_CHUNKED_REDUCTION=1); fi
  timeout 90 flock -n /home/operator/gpu.lock.1 env -u MLX_ROCM_DEQUANT_F32_PIN "${flag_args[@]}" HOME=/var/tmp TMPDIR=/var/tmp XDG_CACHE_HOME=/var/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ROCR_VISIBLE_DEVICES=0 R179_REPO="$lane" R179_EXPECTED_SO_MD5="$md5" R179_OUTPUT_REFERENCE=/var/tmp/r184a-lane/evidence/p13-1218/r179-20261222/reference/graded-phi4-unprofiled.json R179_LABEL="$label" PYTHONPATH="$lane/python:/home/operator/.venvs/mlx-rocm-p13/lib/python3.14/site-packages" MLX_ROCM_QMM_PATH_TRACE=1 MLX_ROCM_RETILE_ATTENTION=0 R179_FLAG_ON=0 /home/operator/.venvs/mlx-rocm-p13/bin/python /var/tmp/r209_probe.py /home/operator/models/Phi-4-mini-instruct-q8full "$root/results/$label.json" > "$root/logs/$label.log" 2>&1
  rc=$?
  done=$(date +%s)
  done_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  printf 'start_iso=%s\ndone_iso=%s\nelapsed_s=%s\nrc=%s\nchunked_reduction=%s\npin=UNSET\nwheel_md5=%s\nrun_form=ONE_TIMED_REPETITION_R209\ncard=NOT_RUN\nspeed_figure=NOT_REPORTED\n' "$start_iso" "$done_iso" "$((done-start))" "$rc" "$flag" "$md5" > "$root/results/session.env"
  grep -E '\[qmm-dcache-stats\]|\[rocm-alloc-stats\]' "$root/logs/$label.log" || true
  return "$rc"
}
run_arm control 0
control_rc=$?
run_arm candidate 1
candidate_rc=$?
round_done_epoch=$(date +%s)
printf 'round_start_iso=%s\nround_done_iso=%s\nround_elapsed_s=%s\nbuild_start_iso=%s\nbuild_done_iso=%s\nbuild_elapsed_s=%s\nbuild_rc=%s\nlibmlx_so_md5=%s\ndurable_wheel_path=%s\ndurable_wheel_md5=%s\ncontrol_rc=%s\ncandidate_rc=%s\ncard_auto=0\ntimed_legs=0\nfull_log=/var/tmp/r209-full.log\n' "$round_start" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$((round_done_epoch-round_start_epoch))" "$round_start" "$build_done" "$((build_done_epoch-round_start_epoch))" "$build_rc" "$md5" "$durable/libmlx.so" "$durable_md5" "$control_rc" "$candidate_rc" > /var/tmp/r209-round-provenance.env
exit "$candidate_rc"
