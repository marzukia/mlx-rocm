#!/bin/bash
# FBANK (cloudy 12-18 reorder, the B bank-check): the FAPHASE attention phase
# split at the prefill shape on the current build (db23de31, the c2b venv).
# Chained after the P1CONF-2 holder releases the GPU (the one-holder
# discipline): wait for the p1conf process to exit, then one probe run.
# nohup so a dropped ssh cannot stall it.
set -u
VENV=${VENV-$HOME/.venvs/mlx-rocm-c2b/bin/python}
SCRIPT=${SCRIPT-/tmp/fbank/fbank_profile.py}
OUT=${OUT-/tmp/fbank}
[ -n "$VENV" ] || { echo "FBANK-ABORT VENV empty"; exit 1; }
[ -n "$SCRIPT" ] || { echo "FBANK-ABORT SCRIPT empty"; exit 1; }
[ -n "$OUT" ] || { echo "FBANK-ABORT OUT empty"; exit 1; }
mkdir -p "$OUT"
cd /home/andryo/mlx-rocm
echo "FBANK-START $(date -u +%H:%M:%S) script_md5=$(md5sum "$SCRIPT" | cut -d" " -f1)"
# the one-holder wait: the P1CONF-2 run releases the GPU first
while ps aux | grep "[p]1conf_profile" | grep -v grep > /dev/null; do
  sleep 5
done
echo "FBANK-HOLDER-RELEASED $(date -u +%H:%M:%S)"
"$VENV" -c "import importlib.metadata as m; print('FBANK-BASEWHEEL', m.version('mlx'))"
"$VENV" "$SCRIPT" > "$OUT/fbank.out" 2>&1
echo "FBANK-RC rc=$?"
echo "FBANK-DONE $(date -u +%H:%M:%S)"
