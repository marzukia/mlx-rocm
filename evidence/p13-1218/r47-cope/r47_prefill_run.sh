#!/bin/bash
set -u
root=/var/tmp/r47-prefill-$$
mkdir -p "$root"
printf '%s\n' "$root" > /var/tmp/r47-prefill-latest
printf 'R47-PREFILL-RUN-DIR %s\n' "$root"
exec 9><HOME>/gpu.lock.1
if ! flock -n 9; then
  echo 'R47-PREFILL-LOCK-HELD' | tee -a "$root/session.log"
  exit 4
fi
start=$(date +%s)
fail=0
run_arm() {
  name=$1
  arm=$2
  py=$3
  md5=$4
  expected=$5
  out="$root/$name"
  mkdir -p "$out"
  if test $(( $(date +%s) - start )) -ge 180; then
    echo "R47-SESSION-BOUND before=$name" | tee -a "$root/session.log"
    return 3
  fi
  echo "R47-$name-START $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$root/session.log"
  unset R41_OUTPUT_REFERENCE MLX_ROCM_DEQUANT_F32_PIN
  TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME="$out/.cache" \
    R41_EXPECTED_SO_MD5="$md5" R41_ARMS="$arm" R41_REPS=10 R41_WARMUPS=3 \
    R41_ROUNDS=1 R41_SAVE_LOGITS=1 R41_STOP_ON_OUTPUT_GATE=0 \
    R41_MAX_TOKENS=0 R41_SESSION_BOUND=180 R46_EXPECT_PATH="$expected" \
    timeout 60 "$py" /var/tmp/r47_prefill_probe.py \
    <HOME>/models/Phi-4-mini-instruct-q8full "$out" > "$out/run.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" > "$out/rc"
  echo "R47-$name-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$rc" | tee -a "$root/session.log"
  if test "$rc" -ne 0; then fail=1; fi
}
run_arm exact420 420 <HOME>/.venvs/mlx-rocm-r45-witness/bin/python f295518bf378d017a73df1bf51e6d547 WMMA || exit $?
run_arm pipe420 420 <HOME>/.venvs/mlx-rocm-r41b/bin/python 948ec28b6eb0874422b52f65b7909d60 PIPE || exit $?
run_arm exact978 978 <HOME>/.venvs/mlx-rocm-r46-measurement/bin/python b11939180c1bb2d06d285c6b4093c60c WMMA || exit $?
run_arm pipe978 978 <HOME>/.venvs/mlx-rocm-r41b/bin/python 948ec28b6eb0874422b52f65b7909d60 PIPE || exit $?
printf 'R47-PREFILL-DONE %s rc=%s elapsed_s=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$fail" "$(( $(date +%s) - start ))" | tee -a "$root/session.log"
exit "$fail"
