#!/bin/bash
set -u
root=/var/tmp/r51-reference-$$
mkdir -p "$root"
printf '%s\n' "$root" > /var/tmp/r51-reference-latest
printf 'R51-REFERENCE-RUN-DIR %s\n' "$root"
exec 9><HOME>/gpu.lock.1
if ! flock -n 9; then
  echo 'R51-LOCK-HELD' | tee -a "$root/session.log"
  exit 4
fi
start=$(date +%s)
: > "$root/session.log"
: > "$root/attempts.log"
gguf=<HOME>/.cache/huggingface/hub/models--unsloth--Phi-4-mini-instruct-GGUF/snapshots/78eb92a46fc37e6b524df991ed9aca9bc6aa7b80/Phi-4-mini-instruct.Q8_0.gguf
prompt=<HOME>/r47-onewheel-worktree/harness/battery/identity_prompt.txt
cli=<HOME>/llama.cpp/build-rocm/bin/llama-cli
profiler=<GUEST_MODELS>/radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3
run_one() {
  mode=$1
  rep=$2
  out="$root/$mode-rep$rep"
  mkdir -p "$out"
  elapsed=$(( $(date +%s) - start ))
  if test "$elapsed" -ge 300; then
    printf 'SESSION_BOUND\n' > "$out/death.txt"
    echo "R51-$mode-rep$rep-DEATH SESSION_BOUND" | tee -a "$root/session.log"
    return 0
  fi
  remaining=$((300 - elapsed))
  echo "R51-$mode-rep$rep-START $(date -u +%Y-%m-%dT%H:%M:%SZ) elapsed=$elapsed remaining=$remaining" | tee -a "$root/session.log"
  ulimit -c 0
  if test "$mode" = plain; then
    TMPDIR=/var/tmp HF_HUB_OFFLINE=1 timeout "$remaining" "$cli" -m "$gguf" -p "$(cat "$prompt")"$'\n' -n 0 --temp 0 -ngl 99 -t 8 -v </dev/null > "$out/run.log" 2>&1
  else
    TMPDIR=/var/tmp HF_HUB_OFFLINE=1 timeout "$remaining" "$profiler" --kernel-trace true --output-format csv --output-directory "$out" -- "$cli" -m "$gguf" -p "$(cat "$prompt")"$'\n' -n 0 --temp 0 -ngl 99 -t 8 -v </dev/null > "$out/run.log" 2>&1
  fi
  rc=$?
  printf '%s\n' "$rc" > "$out/rc"
  printf '%s %s %s %s\n' "$mode" "$rep" "$rc" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$root/attempts.log"
  echo "R51-$mode-rep$rep-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$rc" | tee -a "$root/session.log"
}
for rep in 0 1 2; do
  run_one plain "$rep"
  run_one profile "$rep"
done
printf 'R51-REFERENCE-DONE %s elapsed_s=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(( $(date +%s) - start ))" | tee -a "$root/session.log"
