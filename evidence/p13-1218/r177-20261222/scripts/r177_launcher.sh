#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 3 ]; then
  echo "usage: r177_launcher.sh REPO_ROOT OUT_DIR SCRATCH_ROOT" >&2
  exit 2
fi
REPO_ROOT=$1
OUT_DIR=$2
SCRATCH_ROOT=$3
BASE=a0bdc99da2f4810e468064cadfc537d46cb1a873
REF=evidence/p13-1218/r173-reference-partition
mkdir -p "$OUT_DIR/logs"
rm -rf "$SCRATCH_ROOT"
cp -a "$REPO_ROOT/$REF" "$SCRATCH_ROOT"
TRACE='traces/profiled-a/<HOST>/2561021_kernel_trace.csv'
RAW='raw/reference-profiled-a.json'
md5sum "$REPO_ROOT/$REF/$TRACE" "$SCRATCH_ROOT/$TRACE" "$REPO_ROOT/$REF/$RAW" "$SCRATCH_ROOT/$RAW" >"$OUT_DIR/logs/reference-input-hashes.txt"
set +e
python3 "$REPO_ROOT/$REF/scripts/r173_analyze.py" "$SCRATCH_ROOT" >"$OUT_DIR/logs/reference-analyzer-rerun.log" 2>&1
RC=$?
set -e
printf '%s\n' "$RC" >"$OUT_DIR/logs/reference-analyzer.rc"
cp "$SCRATCH_ROOT/analysis.json" "$OUT_DIR/reference-analyzer-rerun.json"
cp "$SCRATCH_ROOT/terminal.md" "$OUT_DIR/reference-analyzer-rerun-terminal.md"
python3 "$OUT_DIR/scripts/r177_analyze.py" "$REPO_ROOT" "$OUT_DIR" "$SCRATCH_ROOT" "$RC"
python3 "$OUT_DIR/scripts/r177_report.py" "$OUT_DIR"
