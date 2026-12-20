#!/bin/bash
set -u
root=/var/tmp/r52-mistral-$$
mkdir -p "$root/raw"
printf '%s\n' "$root" > /var/tmp/r52-mistral-latest
printf 'MISTRAL-PREFILL-RUN-DIR %s\n' "$root"
exec 9><HOME>/gpu.lock.1
if ! flock -n 9; then
  echo 'MISTRAL-PREFILL-LOCK-HELD' | tee -a "$root/raw/session.log"
  exit 4
fi
start=$(date +%s)
: > "$root/raw/session.log"
echo "MISTRAL-PREFILL-START $(date -u +%Y-%m-%dT%H:%M:%SZ) reps=10 max_tokens=0" | tee -a "$root/raw/session.log"
cd <HOME>/r47-onewheel-worktree || exit 1
RB_REPO=<HOME>/r47-onewheel-worktree RB_REPS=10 RB_CONTINUE_ON_ERROR=1 RB_CHURN_STATE_LABEL=1 \
  TMPDIR=/var/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME="$root/cache" \
  timeout 120 <HOME>/.venvs/mlx-rocm-r20-cpp-6312ad6/bin/python \
  /var/tmp/reading_board_prefill.py mistral-7b \
  <HOME>/.cache/huggingface/hub/models--mlx-community--Mistral-7B-Instruct-v0.3-4bit/snapshots/a4b8f870474b0eb527f466a03fbc187830d271f5 \
  "$root/raw" > "$root/raw/mistral-7b.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$root/raw/rc"
grep -a '^B-RB' "$root/raw/mistral-7b.log" >> "$root/raw/session.log" || true
echo "MISTRAL-PREFILL-DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$rc elapsed_s=$(( $(date +%s)-start ))" | tee -a "$root/raw/session.log"
exit "$rc"
