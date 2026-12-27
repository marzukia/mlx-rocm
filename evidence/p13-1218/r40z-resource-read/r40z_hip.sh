#!/usr/bin/env bash
set -u
OUT=<HOME>/r40z-b-session6
mkdir -p "$OUT/logs" "$OUT/results"
START_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
START_EPOCH=$(date +%s)
CAP_S=120
finalize() {
  rc=$1
  trap - EXIT
  DONE_ISO=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  DONE_EPOCH=$(date +%s)
  ELAPSED=$((DONE_EPOCH - START_EPOCH))
  if [ "$rc" -eq 124 ]; then CAP_STOPPED=1; else CAP_STOPPED=0; fi
  printf 'start_iso=%s\nstart_epoch=%s\ndone_iso=%s\ndone_epoch=%s\nelapsed_s=%s\nrc=%s\ncap_s=%s\ncap_stopped=%s\nwheel_md5=2b522f6e106cea5048dfedd5ddbd97c8\nprofiler=NONE\ndecode=FROZEN\n' "$START_ISO" "$START_EPOCH" "$DONE_ISO" "$DONE_EPOCH" "$ELAPSED" "$rc" "$CAP_S" "$CAP_STOPPED" > "$OUT/results/session.env"
  printf 'R40Z-B-DONE iso=%s elapsed_s=%s rc=%s cap_s=%s cap_stopped=%s\n' "$DONE_ISO" "$ELAPSED" "$rc" "$CAP_S" "$CAP_STOPPED" | tee -a "$OUT/logs/driver.log"
  printf 'DONE iso=%s\n' "$DONE_ISO" > "$OUT/DONE"
  exit "$rc"
}
trap 'finalize $?' EXIT
CMD=(env LD_LIBRARY_PATH=<HOME>/r40y-acc-target2/mlx/lib:/opt/rocm/lib:/opt/rocm/lib64:/usr/lib/x86_64-linux-gnu TMPDIR=/var/tmp timeout 120 <HOME>/.venvs/mlx-rocm/bin/python <HOME>/r40z_hip.py)
printf 'R40Z-B-RESOLVED_COMMAND=' > "$OUT/logs/driver.log"
printf '%q ' "${CMD[@]}" >> "$OUT/logs/driver.log"
printf '\n' >> "$OUT/logs/driver.log"
printf 'R40Z-B-RESOLVED_COMMAND='; printf '%q ' "${CMD[@]}"; printf '\n'
"${CMD[@]}" >> "$OUT/logs/driver.log" 2>&1
rc=$?
exit "$rc"
