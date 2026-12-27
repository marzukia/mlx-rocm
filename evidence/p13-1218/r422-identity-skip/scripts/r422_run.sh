#!/bin/bash
set -u
OUT=/var/tmp/r422-output
LOCK=/var/tmp/gpu.lock.1
PY=<HOME>/.venvs/mlx-rocm-p13/bin/python
PROBE=/var/tmp/r422_probe.py
MODEL=<HOME>/models/Phi-4-mini-instruct-q8full
if [ -e "$OUT" ]; then echo "R422-ABORT output directory exists: $OUT"; exit 2; fi
mkdir -p "$OUT"
exec 9>>"$LOCK"
if ! flock -n 9; then echo 'R422-ABORT gpu lock held'; exit 4; fi
printf '%s\n' 'r422-identity-skip' >&9
LOCKED=1
cleanup() {
  if [ "${LOCKED:-0}" = 1 ]; then flock -u 9; LOCKED=0; fi
}
trap cleanup EXIT
export HOME=<HOME> TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MLX_ROCM_PREFILL_CACHE_RELEASE=0
export R70_GEN_TOKENS=0 R70_OUTPUT_GATE=1
run_probe() {
  arm=$1
  reps=$2
  dir=$3
  repo=$4
  expected=$5
  binary=$6
  change=$7
  mkdir -p "$dir"
  if [ "$repo" = /var/tmp/r309-lane ]; then
    export PYTHONPATH=/var/tmp/r309-lane/python:/var/tmp/r309-python:<HOME>/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
  else
    export PYTHONPATH=/var/tmp/r422-lane/python:/var/tmp/r422-python:<HOME>/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
  fi
  export R70_REPO=$repo R70_EXPECTED_SO_MD5=$expected R70_BINARY_SOURCE=$binary R70_ENGINE_CHANGE=$change R70_REPS=$reps
  if [ "$arm" = on ]; then export MLX_FA_IDENTITY_SKIP=1; else unset MLX_FA_IDENTITY_SKIP; fi
  unset MLX_FA_IDENTITY_COUNTER MLX_FA_RESCALE_ABLATE MLX_FA_V_DOUBLE_BUFFER
  timeout 120s "$PY" "$PROBE" phi4-mini "$MODEL" "$dir" unprofiled >"$dir/log" 2>&1
  rc=$?
  printf 'R422_RUN arm=%s reps=%s repo=%s dir=%s rc=%s\n' "$arm" "$reps" "$repo" "$dir" "$rc" >> "$OUT/RESULTS.txt"
  return "$rc"
}
printf 'R422_START_UTC=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT/STAMPS.txt"
run_probe off 1 "$OUT/shipped-control" /var/tmp/r309-lane 30e465268d539206082cfb8a48d07702 R422_shipped_control R422_SHIPPED_CONTROL; SHIPPED_RC=$?
run_probe off 1 "$OUT/gate-off" /var/tmp/r422-lane fbe106973d1d6bae75e9039c95fc4724 R422_flagged R422_IDENTITY_SKIP; GATE_OFF_RC=$?
run_probe on 1 "$OUT/gate-on" /var/tmp/r422-lane fbe106973d1d6bae75e9039c95fc4724 R422_flagged R422_IDENTITY_SKIP; GATE_ON_RC=$?
if [ "$SHIPPED_RC" -ne 0 ] || [ "$GATE_OFF_RC" -ne 0 ] || [ "$GATE_ON_RC" -ne 0 ]; then
  echo "R422-ABORT output-gate arm rc shipped=$SHIPPED_RC off=$GATE_OFF_RC on=$GATE_ON_RC"
  exit 90
fi
python3 /var/tmp/r418_compare_shipped.py "$OUT/shipped-control/phi4-mini-unprofiled.json" "$OUT/gate-off/phi4-mini-unprofiled.json" | tee -a "$OUT/OUTPUT-GATE.txt"; GATE1_RC=${PIPESTATUS[0]}
python3 /var/tmp/r418_compare_shipped.py "$OUT/shipped-control/phi4-mini-unprofiled.json" "$OUT/gate-on/phi4-mini-unprofiled.json" | tee -a "$OUT/OUTPUT-GATE.txt"; GATE2_RC=${PIPESTATUS[0]}
python3 /var/tmp/r418_compare.py "$OUT/gate-off/phi4-mini-unprofiled.json" "$OUT/gate-on/phi4-mini-unprofiled.json" | tee -a "$OUT/OUTPUT-GATE.txt"; GATE3_RC=${PIPESTATUS[0]}
if [ "$GATE1_RC" -ne 0 ] || [ "$GATE2_RC" -ne 0 ] || [ "$GATE3_RC" -ne 0 ]; then exit 91; fi
printf 'R422_SESSION_START_UTC=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/STAMPS.txt"
SESSION_START=$(date +%s)
run_pair() {
  first=$1
  second=$2
  dir1=$3
  dir2=$4
  now=$(date +%s)
  if [ $((now-SESSION_START)) -ge 600 ]; then echo 'R422-ABORT session bound reached'; return 92; fi
  run_probe "$first" 21 "$dir1" /var/tmp/r422-lane fbe106973d1d6bae75e9039c95fc4724 R422_flagged R422_IDENTITY_SKIP; RC1=$?
  if [ "$RC1" -ne 0 ]; then return "$RC1"; fi
  run_probe "$second" 21 "$dir2" /var/tmp/r422-lane fbe106973d1d6bae75e9039c95fc4724 R422_flagged R422_IDENTITY_SKIP; RC2=$?
  if [ "$RC2" -ne 0 ]; then return "$RC2"; fi
  python3 /var/tmp/r418_compare.py "$dir1/phi4-mini-unprofiled.json" "$dir2/phi4-mini-unprofiled.json" | tee -a "$OUT/OUTPUT-GATE.txt"
  return "${PIPESTATUS[0]}"
}
run_pair off on "$OUT/run1-off" "$OUT/run2-on"; PAIR1_RC=$?
if [ "$PAIR1_RC" -ne 0 ]; then exit "$PAIR1_RC"; fi
run_pair on off "$OUT/run3-on" "$OUT/run4-off"; PAIR2_RC=$?
if [ "$PAIR2_RC" -ne 0 ]; then exit "$PAIR2_RC"; fi
run_pair off on "$OUT/run5-off" "$OUT/run6-on"; PAIR3_RC=$?
if [ "$PAIR3_RC" -ne 0 ]; then exit "$PAIR3_RC"; fi
run_pair on off "$OUT/run7-on" "$OUT/run8-off"; PAIR4_RC=$?
if [ "$PAIR4_RC" -ne 0 ]; then exit "$PAIR4_RC"; fi
for dir in "$OUT"/run*; do
  python3 /var/tmp/r418_compare_shipped.py "$OUT/shipped-control/phi4-mini-unprofiled.json" "$dir/phi4-mini-unprofiled.json" | tee -a "$OUT/OUTPUT-GATE.txt"
  rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then exit 94; fi
done
: > "$OUT/FLAG-TRUTH.txt"
for dir in "$OUT"/gate-off "$OUT"/gate-on "$OUT"/run*; do
  case "$dir" in *-on|*on) expected=1;; *) expected=0;; esac
  count=$(grep -c "^\\[wmma-identity-skip\\] MLX_FA_IDENTITY_SKIP=$expected$" "$dir/log" 2>/dev/null || true)
  printf '%s expected=%s count=%s\n' "$dir" "$expected" "$count" >> "$OUT/FLAG-TRUTH.txt"
  if [ "$count" -lt 1 ]; then exit 95; fi
done
python3 - "$OUT" <<'PY' > "$OUT/LAYOUT-CHECK.txt"
import re,sys
from pathlib import Path
root=Path(sys.argv[1])
failed=False
for log in sorted(root.glob('*/log')):
    values=[int(x) for x in re.findall(r'dynamic_smem=(\d+)',log.read_text(errors='replace'))]
    if not values or max(values)>32768:
        failed=True
    print(log.parent.name, 'dynamic_smem_max='+str(max(values) if values else None))
sys.exit(1 if failed else 0)
PY
LAYOUT_RC=$?
printf 'R422_DONE_UTC=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/STAMPS.txt"
if [ "$LAYOUT_RC" -ne 0 ]; then exit 96; fi
flock -u 9
LOCKED=0
trap - EXIT
echo 'R422-SESSION-DONE rc=0'
exit 0
