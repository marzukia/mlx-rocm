#!/bin/bash
set -u
OUT=${R454_G9B_OUT:-/var/tmp/r454-g9b-output}
TOOLS=${R454_G9B_TOOLS:-/var/tmp/r454-g9b-tools}
PROBE=$TOOLS/r454_g9b_probe.py
PY=$HOME/.venvs/mlx-rocm-p13/bin/python
CLI=$HOME/llama.cpp/build-rocm/bin/llama-cli
GGUF=$HOME/.cache/huggingface/hub/models--unsloth--Phi-4-mini-instruct-GGUF/snapshots/78eb92a46fc37e6b524df991ed9aca9bc6aa7b80/Phi-4-mini-instruct.Q8_0.gguf
PROMPT_TEXT=/var/tmp/r446-main/harness/battery/identity_prompt.txt
EXPECTED_GGUF=638ab78d9a60d636c768b0f0dbf9dcf7
EXPECTED_PROMPT=d28eebdebd0506d676e1eda51a4d2638e4ec5769f18eb9fac5ac7199a1a0dbbc
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo 'GATE9B-ABORT output exists'; exit 2; fi
mkdir -p "$OUT"
: >"$OUT/session.log"
exec 9>>/var/tmp/gpu.lock.1
if ! flock -n 9; then echo 'GATE9B-ABORT gpu lock held' | tee -a "$OUT/session.log"; exit 4; fi
printf '%s\n' 'r454-gate9b-ruling-4524' >&9
ulimit -c 0
export TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROCR_VISIBLE_DEVICES=0
export R454_G9B_OUT="$OUT" R454_G9B_START_BOUND=60
abort() { printf 'GATE9B_ABORT reason=%s\n' "$1" | tee -a "$OUT/session.log"; exit 5; }
[ -x "$CLI" ] || abort CLI_MISSING
[ -e "$GGUF" ] || abort GGUF_MISSING
[ -f "$PROMPT_TEXT" ] || abort PROMPT_MISSING
version=$("$CLI" --version 2>&1 | head -2)
case "$version" in *f10ff3b*) ;; *) abort REFERENCE_BUILD_MISMATCH;; esac
model_md5=$(md5sum "$GGUF" | cut -d' ' -f1)
model_size=$(stat -L -c '%s' "$GGUF")
prompt_sha=$(sha256sum "$PROMPT_TEXT" | cut -d' ' -f1)
[ "$model_md5" = "$EXPECTED_GGUF" ] || abort MODEL_MD5_MISMATCH
[ "$prompt_sha" = "$EXPECTED_PROMPT" ] || abort PROMPT_SHA_MISMATCH
prompt_value=$(cat "$PROMPT_TEXT")
{
  printf 'CLI=%s\nGGUF=%s\nPROMPT_TEXT=%s\nPROMPT_SHA256=%s\nMODEL_SIZE_BYTES=%s\nMODEL_MD5=%s\nVERSION=%s\nCOMMAND=' "$CLI" "$GGUF" "$PROMPT_TEXT" "$prompt_sha" "$model_size" "$model_md5" "$version"
  printf '%q ' "$CLI" -m "$GGUF" -p "$prompt_value" -n 512 --temp 0 -ngl 99 -t 8 -v
  printf '\n'
} >"$OUT/command.log"
"$CLI" --help >"$OUT/cli-help.log" 2>&1
{
  printf 'GATE9B_PREFLIGHT cli=%s gguf=%s model_size_bytes=%s model_md5=%s prompt_sha256=%s\n' "$CLI" "$GGUF" "$model_size" "$model_md5" "$prompt_sha"
  printf 'GATE9B_VERSION %s\n' "$version"
  cat "$OUT/command.log"
} >>"$OUT/session.log"
printf 'GATE9B_START iso=%s bound=60 starts=5 frozen_decode=111.7 frozen_prefill=9609.1\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$OUT/session.log"
run_rc=0
for index in 1 2 3 4 5; do
  printf 'GATE9B_START_%s iso=%s bound_s=60 first_in_session=%s\n' "$index" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$([ "$index" = 1 ] && echo true || echo false)" | tee -a "$OUT/session.log"
  python3 "$PROBE" "$index" "$CLI" "$GGUF" "$PROMPT_TEXT" >>"$OUT/session.log" 2>&1
  rc=$?
  printf 'GATE9B_DONE_%s iso=%s rc=%s\n' "$index" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$rc" | tee -a "$OUT/session.log"
  [ -f "$OUT/start$index.json" ] || run_rc=1
done
result_files=$(find "$OUT" -maxdepth 1 -type f -name 'start*.json' | wc -l)
printf 'GATE9B_DONE iso=%s rc=%s result_files=%s expected=5\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$run_rc" "$result_files" | tee -a "$OUT/session.log"
exit "$run_rc"
