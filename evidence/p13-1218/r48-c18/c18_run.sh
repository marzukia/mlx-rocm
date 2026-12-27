#!/bin/bash
set -u
root=/var/tmp/r48-c18-$$
mkdir -p "$root"
printf '%s\n' "$root" > /var/tmp/r48-c18-latest
printf 'R48-C18-RUN-DIR %s\n' "$root"
exec 9><HOME>/gpu.lock.1
if ! flock -n 9; then
  echo 'R48-C18-LOCK-HELD' | tee -a "$root/session.log"
  exit 4
fi
start=$(date +%s)
: > "$root/session.log"
run_arm() {
  name=$1
  model_id=$2
  model_src=$3
  n=$4
  expected=$5
  knob=$6
  out="$root/$name"
  mkdir -p "$out"
  elapsed=$(( $(date +%s) - start ))
  if test "$elapsed" -ge 300; then
    printf 'SESSION_BOUND\n' > "$out/death.txt"
    echo "R48-$name-DEATH SESSION_BOUND elapsed=$elapsed" | tee -a "$root/session.log"
    return 0
  fi
  remaining=$((300 - elapsed))
  echo "R48-$name-START $(date -u +%Y-%m-%dT%H:%M:%SZ) elapsed=$elapsed remaining=$remaining" | tee -a "$root/session.log"
  unset R41_OUTPUT_REFERENCE MLX_ROCM_DEQUANT_F32_PIN
  TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME="$out/.cache" \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    R41_EXPECTED_SO_MD5=c23b6b484fece64dff1b337cc622a796 R41_ARMS="$n" \
    R41_REPS=1 R41_WARMUPS=1 R41_ROUNDS=1 R41_SAVE_LOGITS=1 \
    R41_STOP_ON_OUTPUT_GATE=0 R41_MAX_TOKENS=1 R41_SESSION_BOUND="$remaining" \
    R46_EXPECT_PATH="$expected" R47_WMMA_KNOB="$knob" R47_CACHE_ZERO=0 \
    MLX_ROCM_WMMA_QMM="$knob" \
    timeout "$remaining" <HOME>/.venvs/mlx-rocm-r47-onewheel/bin/python \
    /var/tmp/c18_prefill_probe.py "$model_src" "$out" > "$out/run.log" 2>&1
  rc=$?
  printf '%s\n' "$rc" > "$out/rc"
  if test "$rc" -ne 0; then
    grep -E 'R41-ERROR|Traceback|RuntimeError|PATH_GATE|Error' "$out/run.log" | tail -1 > "$out/death-line.txt" || true
    echo "R48-$name-DEATH rc=$rc" | tee -a "$root/session.log"
    return 0
  fi
  if ! test -f "$out/hidden_arm$n.npy" || ! test -f "$out/logits_arm$n.npy"; then
    echo 'MISSING_WITNESS_INPUT' > "$out/death.txt"
    echo "R48-$name-DEATH missing witness input" | tee -a "$root/session.log"
    return 0
  fi
  witness="$out/witness"
  mkdir -p "$witness"
  elapsed=$(( $(date +%s) - start ))
  remaining=$((300 - elapsed))
  if test "$remaining" -le 0; then
    printf 'SESSION_BOUND\n' > "$out/death.txt"
    echo "R48-$name-DEATH SESSION_BOUND_BEFORE_WITNESS" | tee -a "$root/session.log"
    return 0
  fi
  TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME="$witness/.cache" \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    timeout "$remaining" <HOME>/.venvs/mlx-rocm-r47-onewheel/bin/python \
    /var/tmp/r43_f64_probe.py cpu <HOME>/r47-onewheel-worktree \
    "$model_src" "$out/hidden_arm$n.npy" "$witness" > "$witness/run.log" 2>&1
  wrc=$?
  printf '%s\n' "$wrc" > "$witness/rc"
  if test "$wrc" -ne 0; then
    grep -E 'R43|Traceback|RuntimeError|Error' "$witness/run.log" | tail -1 > "$out/death-line.txt" || true
    echo "R48-$name-DEATH witness_rc=$wrc" | tee -a "$root/session.log"
    return 0
  fi
  <HOME>/.venvs/mlx-rocm-r47-onewheel/bin/python /var/tmp/c18_compare.py "$out" "$n" > "$out/compare.log" 2>&1
  crc=$?
  printf '%s\n' "$crc" > "$out/compare-rc"
  if test "$crc" -ne 0; then
    echo "R48-$name-DEATH compare_rc=$crc" | tee -a "$root/session.log"
    return 0
  fi
  echo "R48-$name-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=0" | tee -a "$root/session.log"
}
run_arm llama31_419_pipe llama31-8b <HOME>/.cache/huggingface/hub/models--mlx-community--Llama-3.1-8B-Instruct-4bit/snapshots/90215b22ec18e72f623dde2ea7af4097025160e2 420 PIPE 0
run_arm llama31_419_exact llama31-8b <HOME>/.cache/huggingface/hub/models--mlx-community--Llama-3.1-8B-Instruct-4bit/snapshots/90215b22ec18e72f623dde2ea7af4097025160e2 420 WMMA 1
run_arm llama31_977_pipe llama31-8b <HOME>/.cache/huggingface/hub/models--mlx-community--Llama-3.1-8B-Instruct-4bit/snapshots/90215b22ec18e72f623dde2ea7af4097025160e2 978 PIPE 0
run_arm llama31_977_exact llama31-8b <HOME>/.cache/huggingface/hub/models--mlx-community--Llama-3.1-8B-Instruct-4bit/snapshots/90215b22ec18e72f623dde2ea7af4097025160e2 978 WMMA 1
run_arm mistral_419_pipe mistral-7b <HOME>/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5 420 PIPE 0
run_arm mistral_419_exact mistral-7b <HOME>/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5 420 WMMA 1
printf 'R48-C18-DONE %s elapsed_s=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(( $(date +%s) - start ))" | tee -a "$root/session.log"
