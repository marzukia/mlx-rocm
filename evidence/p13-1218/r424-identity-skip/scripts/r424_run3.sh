#!/bin/bash
set -u
OUT=/var/tmp/r424-output3
LOCK=/var/tmp/gpu.lock.1
PY=<HOME>/.venvs/mlx-rocm-p13/bin/python
PROBE=/var/tmp/r422_probe.py
SUMMARY=/var/tmp/r424_skip_summary.py
MODEL=<HOME>/models/Phi-4-mini-instruct-q8full
SHIPPED=/var/tmp/r422-output/shipped-control/phi4-mini-unprofiled.json
if [ -e "$OUT" ]; then echo "R424-ABORT output directory exists: $OUT"; exit 2; fi
if [ ! -f "$SHIPPED" ]; then echo 'R424-ABORT shipped control missing'; exit 3; fi
mkdir -p "$OUT"
exec 9>>"$LOCK"
if ! flock -n 9; then echo 'R424-ABORT gpu lock held'; exit 4; fi
printf '%s\n' 'r424-identity-skip' >&9
LOCKED=1
cleanup() {
  if [ "${LOCKED:-0}" = 1 ]; then flock -u 9; LOCKED=0; fi
}
trap cleanup EXIT
export HOME=<HOME> TMPDIR=/var/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MLX_ROCM_PREFILL_CACHE_RELEASE=0
export PYTHONPATH=/var/tmp/r424-lane3/python:/var/tmp/r424-python3:<HOME>/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
export R70_REPO=/var/tmp/r424-lane3 R70_EXPECTED_SO_MD5=bcef4da3ccaaac8b82aa09d71307c2d0
export R70_BINARY_SOURCE=R424_identity_skip R70_ENGINE_CHANGE=R424_IDENTITY_SKIP
export R70_GEN_TOKENS=0 R70_OUTPUT_GATE=1
: > "$OUT/SKIP-COUNTS.txt"
run_probe() {
  arm=$1
  dir=$2
  mkdir -p "$dir"
  if [ "$arm" = on ]; then export MLX_FA_IDENTITY_SKIP=1; else unset MLX_FA_IDENTITY_SKIP; fi
  unset MLX_FA_IDENTITY_COUNTER MLX_FA_RESCALE_ABLATE MLX_FA_V_DOUBLE_BUFFER
  export R70_REPS=21
  timeout 120s "$PY" "$PROBE" phi4-mini "$MODEL" "$dir" unprofiled >"$dir/log" 2>&1
  rc=$?
  if [ "$rc" -eq 0 ]; then
    python3 "$SUMMARY" "$dir/log" "$dir/phi4-mini-unprofiled.json" >> "$OUT/SKIP-COUNTS.txt" 2>&1
    summary_rc=$?
    if [ "$summary_rc" -ne 0 ]; then rc=$summary_rc; fi
  fi
  printf 'R424_RUN arm=%s reps=21 dir=%s rc=%s\n' "$arm" "$dir" "$rc" >> "$OUT/RESULTS.txt"
  return "$rc"
}
printf 'R424_START_UTC=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT/STAMPS.txt"
printf 'R424_SHIPPED_CONTROL=%s\n' "$SHIPPED" >> "$OUT/STAMPS.txt"
printf 'R424_SESSION_START_UTC=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/STAMPS.txt"
SESSION_START=$(date +%s)
run_pair() {
  first=$1
  second=$2
  dir1=$3
  dir2=$4
  now=$(date +%s)
  if [ $((now-SESSION_START)) -ge 600 ]; then echo 'R424-ABORT session bound reached'; return 92; fi
  run_probe "$first" "$dir1"; RC1=$?
  if [ "$RC1" -ne 0 ]; then return "$RC1"; fi
  run_probe "$second" "$dir2"; RC2=$?
  if [ "$RC2" -ne 0 ]; then return "$RC2"; fi
  python3 /var/tmp/r418_compare.py "$dir1/phi4-mini-unprofiled.json" "$dir2/phi4-mini-unprofiled.json" | tee -a "$OUT/OUTPUT-GATE-SESSION.txt"
  return "${PIPESTATUS[0]}"
}
run_pair off on "$OUT/run1-off" "$OUT/run2-on"; P1=$?
if [ "$P1" -ne 0 ]; then exit "$P1"; fi
python3 /var/tmp/r418_compare_shipped.py "$SHIPPED" "$OUT/run1-off/phi4-mini-unprofiled.json" | tee -a "$OUT/OUTPUT-GATE-SESSION.txt"; G1=${PIPESTATUS[0]}
python3 /var/tmp/r418_compare_shipped.py "$SHIPPED" "$OUT/run2-on/phi4-mini-unprofiled.json" | tee -a "$OUT/OUTPUT-GATE-SESSION.txt"; G2=${PIPESTATUS[0]}
if [ "$G1" -ne 0 ] || [ "$G2" -ne 0 ]; then exit 91; fi
run_pair on off "$OUT/run3-on" "$OUT/run4-off"; P2=$?
if [ "$P2" -ne 0 ]; then exit "$P2"; fi
run_pair off on "$OUT/run5-off" "$OUT/run6-on"; P3=$?
if [ "$P3" -ne 0 ]; then exit "$P3"; fi
run_pair on off "$OUT/run7-on" "$OUT/run8-off"; P4=$?
if [ "$P4" -ne 0 ]; then exit "$P4"; fi
run_pair off on "$OUT/run9-off" "$OUT/run10-on"; P5=$?
if [ "$P5" -ne 0 ]; then exit "$P5"; fi
run_pair on off "$OUT/run11-on" "$OUT/run12-off"; P6=$?
if [ "$P6" -ne 0 ]; then exit "$P6"; fi
run_pair off on "$OUT/run13-off" "$OUT/run14-on"; P7=$?
if [ "$P7" -ne 0 ]; then exit "$P7"; fi
run_pair on off "$OUT/run15-on" "$OUT/run16-off"; P8=$?
if [ "$P8" -ne 0 ]; then exit "$P8"; fi
run_pair off on "$OUT/run17-off" "$OUT/run18-on"; P9=$?
if [ "$P9" -ne 0 ]; then exit "$P9"; fi
run_pair on off "$OUT/run19-on" "$OUT/run20-off"; P10=$?
if [ "$P10" -ne 0 ]; then exit "$P10"; fi
run_pair off on "$OUT/run21-off" "$OUT/run22-on"; P11=$?
if [ "$P11" -ne 0 ]; then exit "$P11"; fi
run_pair on off "$OUT/run23-on" "$OUT/run24-off"; P12=$?
if [ "$P12" -ne 0 ]; then exit "$P12"; fi
: > "$OUT/FLAG-TRUTH.txt"
for dir in "$OUT"/run*; do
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
printf 'R424_DONE_UTC=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/STAMPS.txt"
if [ "$LAYOUT_RC" -ne 0 ]; then exit 96; fi
flock -u 9
LOCKED=0
trap - EXIT
echo 'R424-SESSION-DONE rc=0'
exit 0
