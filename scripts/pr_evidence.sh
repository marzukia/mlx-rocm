#!/usr/bin/env bash
# PR evidence: run the full gauntlet, attach the report to the current PR.
# A PR without a fresh green evidence run is not merge-ready.
set -euo pipefail
cd "$(dirname "$0")/.."

TAG="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="reports/pr_$TAG"
echo "gauntlet -> $OUT"
python3 harness/run.py --gauntlet --trace-kernels --out "$OUT"

PR="$(gh pr view --json number -q .number 2>/dev/null || true)"
if [ -n "$PR" ]; then
  gh pr comment "$PR" --body-file "$OUT/report.md"
  echo "evidence posted to PR #$PR"
else
  echo "no open PR on this branch - evidence at $OUT/report.md"
fi
