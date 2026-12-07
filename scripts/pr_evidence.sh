#!/usr/bin/env bash
# PR evidence: run the full gauntlet, attach the report to the current PR.
# A PR without a fresh green evidence run is not merge-ready.
# Guard wave (review F5/F13): fail-closed when no PR resolves, machine line
# binds the comment to the exact run, venv python explicit, run-uuid out dir
# (no same-minute overwrite).
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${VENV:-$HOME/.venvs/mlx-rocm}/bin/python3"
[ -x "$PY" ] || PY=python3

TAG="$(date -u +%Y%m%dT%H%M%SZ)_$(printf '%04x' $RANDOM)"
OUT="reports/pr_$TAG"
echo "gauntlet -> $OUT"
"$PY" harness/run.py --gauntlet --trace-kernels --out "$OUT"

PR="$(gh pr view --json number -q .number || true)"
if [ -z "$PR" ]; then
  echo "FAIL-CLOSED: no open PR on this branch - evidence must ride a PR (F5)" >&2
  exit 2
fi

COMMIT="$(git rev-parse HEAD)"
DIRTY="$(git status --porcelain | wc -l | tr -d ' ')"
REPORT_MD5="$(md5sum "$OUT/report.md" | cut -d' ' -f1)"
MANI_MD5="$(cat "$OUT"/run-manifest-*.json | md5sum | cut -d' ' -f1)"
{
  cat "$OUT/report.md"
  echo
  echo "---"
  echo "machine: commit ${COMMIT} dirty=${DIRTY} report-md5 ${REPORT_MD5} manifests-md5 ${MANI_MD5}"
} > "$OUT/report-posted.md"
gh pr comment "$PR" --body-file "$OUT/report-posted.md"
echo "evidence posted to PR #$PR (bound: commit + report-md5 + manifests-md5)"
