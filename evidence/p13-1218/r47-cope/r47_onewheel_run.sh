#!/bin/bash
set -u
root=/var/tmp/r47-onewheel-$$
mkdir -p "$root"
printf '%s\n' "$root" > /var/tmp/r47-onewheel-latest
printf 'R47-ONEWHEEL-RUN-DIR %s\n' "$root"
exec 9><HOME>/gpu.lock.1
if ! flock -n 9; then
  echo 'R47-ONEWHEEL-LOCK-HELD' | tee -a "$root/session.log"
  exit 4
fi
start=$(date +%s)
run_arm() {
  name=$1
  expected=$2
  wmma_knob=$3
  cache_zero=$4
  cache_bytes=$5
  out="$root/$name"
  mkdir -p "$out"
  if test $(( $(date +%s) - start )) -ge 240; then
    echo "R47-SESSION-BOUND before=$name" | tee -a "$root/session.log"
    return 3
  fi
  echo "R47-$name-START $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$root/session.log"
  unset R41_OUTPUT_REFERENCE MLX_ROCM_DEQUANT_F32_PIN
  TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME="$out/.cache" \
    R41_EXPECTED_SO_MD5=c23b6b484fece64dff1b337cc622a796 R41_ARMS=420 \
    R41_REPS=10 R41_WARMUPS=3 R41_ROUNDS=1 R41_SAVE_LOGITS=1 \
    R41_STOP_ON_OUTPUT_GATE=0 R41_MAX_TOKENS=0 R41_SESSION_BOUND=240 \
    R46_EXPECT_PATH="$expected" R47_WMMA_KNOB="$wmma_knob" \
    MLX_ROCM_WMMA_QMM="$wmma_knob" R47_CACHE_ZERO="$cache_zero" \
    MLX_ROCM_QMM_DEQUANT_CACHE_MAX_BYTES="$cache_bytes" \
    timeout 60 <HOME>/.venvs/mlx-rocm-r47-onewheel/bin/python \
    /var/tmp/r47_prefill_probe.py <HOME>/models/Phi-4-mini-instruct-q8full "$out" \
    > "$out/run.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" > "$out/rc"
  echo "R47-$name-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$rc" | tee -a "$root/session.log"
  return "$rc"
}
run_arm exact419 WMMA 1 0 0 || exit $?
run_arm pipe419 PIPE 0 0 0 || exit $?
run_arm cold_pipe419 PIPE 0 1 0 || exit $?
printf 'R47-ONEWHEEL-DONE %s rc=0 elapsed_s=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(( $(date +%s) - start ))" | tee -a "$root/session.log"
