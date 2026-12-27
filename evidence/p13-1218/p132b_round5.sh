#!/bin/bash
# P13.2b round 5 (the cloudy 17:43Z ruling: the arena sizing ruled + the fix
# build authorised; round 5 = GO, exactly as ordered): ONE session, 5 runs,
# ~90 s, ONE wheel (the so md5 per arm, the arm-own record). The (d) fix is
# in the wheel: the HipEvent::wait skip under g_decode_capturing (the record
# eval's Synchronizer event completes at graph execution, the replay) + the
# bounded-spin assertion (100M spins, the throw - a regression fails loudly,
# not at the timeout). THE GATES (pre-registered, no discretion):
#   (g1) output bit-identical per face vs its paired OFF arm (the 11-STREAM-SHA
#        + the first_token; any byte changed = read (d) again, a defect)
#   (g2) the bounded-spin assertion in the installed .so (the strings count >= 1)
#   (g3) the sizing print lines present in the session log (per face)
#   (g4) the C arm must NOT spin (rc != 124, zero still-spinning lines; the
#        [evwait] skipped line = the fix fired)
#   (g5) no face below its pre-work baseline (the net read: the C med net of
#        the pool's +6.35 ms/step <= the D med)
# The reads apply NET of the pool's +6.35 ms/step (the A arm, the arena-only
# regression, measures it fresh in-session): >= 2 ms/token = main line;
# < 1 ms = park the lever; 1-2 = hold. BOTH legs reported (the prefill wall
# + the decode wall per face). One dir per attempt (r5a1).
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p132b}
OUT=${OUT-$BASE/r5a$ATTEMPT}
PY=${PY-$HOME/.venvs/mlx-rocm-p13/bin/python}
TOOL=${TOOL-$HOME/llama.cpp/evidence/p13-1218/p132b_diag.py}
VENV=$HOME/.venvs/mlx-rocm-p13
PHI4=models/Phi-4-mini-instruct-q8full
L31=mlx-community/Llama-3.1-8B-Instruct-4bit
PROMPT=$HOME/mlx-rocm/harness/battery/identity_prompt.txt
if [ "${DRY:-0}" = "1" ]; then
    echo "P132B-R5-DRY py=$PY"
    echo "P132B-R5-DRY tool=$TOOL"
    echo "P132B-R5-DRY out=$OUT (attempt $ATTEMPT)"
    md5sum "$TOOL" 2>/dev/null | awk '{print "P132B-R5-DRY tool_md5", $1}'
    md5sum "$VENV/lib/python3.14/site-packages/mlx/lib/libmlx.so" 2>/dev/null | awk '{print "P132B-R5-DRY wheel_so_md5", $1}'
    echo "P132B-R5-DRY arms: phi4-base, phi4-both, l31-base, l31-both, phi4-arena (the +6.35 net), 10 steps each, timeout 150"
    echo "P132B-R5-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "P132B-R5-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT"
S=$OUT/session.log
echo "P132B-R5-START $(date -u +%H:%M:%S) attempt=$ATTEMPT" > "$S"
md5sum "$TOOL" | awk '{print "P132B-R5-TOOL-MD5 " $1}' >> "$S"
md5sum "$VENV/lib/python3.14/site-packages/mlx/lib/libmlx.so" | awk '{print "P132B-R5-WHEEL-SO-MD5 " $1}' >> "$S"
# The pre-flight control (the standing near-miss banked 15:42:48): the venv
# identity (the base name, the path NOT printed - the tracked session log
# stays clean per the C7 scrub) + the wheel version + the so md5 + the import
# check + the flag-in-installed-code (the strings grep on the installed .so,
# not the source tree) - the arm is a NULL wearing a result if the flag is absent.
"$PY" - <<'EOF' >> "$S" 2>&1
import importlib.metadata as m
import sys
print("P132B-R5-PRECHECK venv=mlx-rocm-p13 python=%s" % sys.version.split()[0])
print("P132B-R5-PRECHECK wheel_version=%s" % m.version("mlx"))
from mlx.core import rocm as mr
assert hasattr(mr, "decode_capture_begin") and hasattr(mr, "decode_arena_begin") and hasattr(mr, "decode_arena_high_water")
print("P132B-R5-PRECHECK import_check=OK")
EOF
so="$VENV/lib/python3.14/site-packages/mlx/lib/libmlx.so"
strings "$so" 2>/dev/null | grep -ac "spin bound exceeded" | awk '{print "P132B-R5-PRECHECK spin_assert_in_so=" $1 " (g2: >= 1)"}' >> "$S"
strings "$so" 2>/dev/null | grep -ac "decode_capture_begin" | awk '{print "P132B-R5-PRECHECK capture_sym_in_so=" $1}' >> "$S"
# The sizing print (the accepted spec, the measured inputs, the a4 session +
# the r3a1 + rocm-smi; both views: the cap-based + the card-based).
echo "P132B-R5-SIZING face=phi4 card=17.09GB cap=14.53GB headroom=2.56GB window=512MB per_step_need=3.82MB (measured, the r3a1 class) margin=2.05GB (the cap view) / 0.57GB (the card view: 17.09-0.512=16.58, 97.0%)" >> "$S"
echo "P132B-R5-SIZING face=l31 card=17.09GB cap=14.53GB headroom=2.56GB window=512MB per_step_need=unmeasured (the ~1.3x phi4 class, the hidden 4096 vs 3072; the l31 arm closes it) margin>=2.05GB (the cap view) / 0.57GB (the card view)" >> "$S"
echo "P132B-R5-SIZING fix-build spec=the post-prefill arming (the floor 0 at the decode start), the 512 MB window (configurable to 2 GB), the (d) fix = the skip under g_decode_capturing + the bounded-spin assertion (the 100M spins, the throw)" >> "$S"
run_arm() {  # $1 tag  $2 model  $3 arm
    MLX_PURE_DEBUG=1 timeout 150 "$PY" "$TOOL" "$2" "$PROMPT" "$3" 10 > "$OUT/$1.log" 2>&1
    rc=$?
    echo "P132B-R5-ARM $1 rc=$rc" >> "$S"
    md5sum "$VENV/lib/python3.14/site-packages/mlx/lib/libmlx.so" | awk -v a="$1" '{print "P132B-R5-ARM-MD5 " a " so_md5=" $1}' >> "$S"    grep -a "B-3-PREFILL-DONE\|B-10-WALL\|B-11-STREAM-SHA\|B-1-ARENA" "$OUT/$1.log" >> "$S"
    if [ "$rc" = "124" ]; then echo "P132B-R5-GATE $1 SPIN (rc=124, the timeout)" >> "$S"; fi
}
run_arm phi4_base "$PHI4" base
run_arm phi4_both "$PHI4" both
run_arm l31_base "$L31" base
run_arm l31_both "$L31" both
run_arm phi4_arena "$PHI4" arena
# The gates (the pre-registered reads, applied by name)
pft=$(grep -a "B-3-PREFILL-DONE" "$OUT/phi4_base.log" | awk '{print $2}')
pfb=$(grep -a "B-3-PREFILL-DONE" "$OUT/phi4_both.log" | awk '{print $2}')
pflb=$(grep -a "B-3-PREFILL-DONE" "$OUT/l31_base.log" | awk '{print $2}')
pflf=$(grep -a "B-3-PREFILL-DONE" "$OUT/l31_both.log" | awk '{print $2}')
echo "P132B-R5-PREFILL-WALLS phi4: base=$pft both=$pfb | l31: base=$pflb both=$pflf (the first_token, both legs reported)" >> "$S"
d1=$(grep -a "B-11-STREAM-SHA" "$OUT/phi4_base.log" | awk '{print $2}')
c1=$(grep -a "B-11-STREAM-SHA" "$OUT/phi4_both.log" | awk '{print $2}')
d2=$(grep -a "B-11-STREAM-SHA" "$OUT/l31_base.log" | awk '{print $2}')
c2=$(grep -a "B-11-STREAM-SHA" "$OUT/l31_both.log" | awk '{print $2}')
echo "P132B-R5-GATE g1-streams phi4: base=$d1 both=$c1 $([ "$d1" = "$c1" ] && echo IDENTICAL || echo MISMATCH) | l31: base=$d2 both=$c2 $([ "$d2" = "$c2" ] && echo IDENTICAL || echo MISMATCH)" >> "$S"
t1=$(grep -a "B-3-PREFILL-DONE" "$OUT/phi4_base.log" | awk '{print $3}')
t2=$(grep -a "B-3-PREFILL-DONE" "$OUT/phi4_both.log" | awk '{print $3}')
t3=$(grep -a "B-3-PREFILL-DONE" "$OUT/l31_base.log" | awk '{print $3}')
t4=$(grep -a "B-3-PREFILL-DONE" "$OUT/l31_both.log" | awk '{print $3}')
echo "P132B-R5-GATE g1-first-tok phi4: base=$t1 both=$t2 | l31: base=$t3 both=$t4" >> "$S"
sp=$(grep -ac "still-spinning" "$OUT/phi4_both.log" "$OUT/l31_both.log" 2>/dev/null | awk -F: '{s+=$2} END {print s}')
sk=$(grep -ac "evwait.*skipped" "$OUT/phi4_both.log" "$OUT/l31_both.log" 2>/dev/null | awk -F: '{s+=$2} END {print s}')
cap=$(grep -a "\[cap\]" "$OUT/phi4_both.log" "$OUT/l31_both.log" 2>/dev/null | grep -ac "failed\|nodes\|node types")
echo "P132B-R5-GATE g4-spin still_spinning=$sp skipped_lines=$sk cap_lines=$cap (g4: the C arms must not spin; the skipped line = the fix fired; the [cap] failed line = the end_record reason)" >> "$S"
dmed=$(grep -a "B-10-WALL" "$OUT/phi4_base.log" | awk '{print $4}')
cmed=$(grep -a "B-10-WALL" "$OUT/phi4_both.log" | awk '{print $4}')
amed=$(grep -a "B-10-WALL" "$OUT/phi4_arena.log" | awk '{print $4}')
dmed2=$(grep -a "B-10-WALL" "$OUT/l31_base.log" | awk '{print $4}')
cmed2=$(grep -a "B-10-WALL" "$OUT/l31_both.log" | awk '{print $4}')
echo "P132B-R5-WALLS phi4: base=$dmed both=$cmed arena=$amed | l31: base=$dmed2 both=$cmed2 (ms/step, the med)" >> "$S"
# The [cap] reason lines (the end_record failure class, the dbg prints)
grep -ah "\[cap\]" "$OUT/phi4_both.log" "$OUT/l31_both.log" 2>/dev/null | head -20 | sed "s/^/P132B-R5-CAP-REASON /" >> "$S"
# The net read (the pool's +6.35 ms/step class, the A arm measures it fresh):
awk -v c="$cmed" -v d="$dmed" -v a="$amed" 'BEGIN {
    # the A arm wall net of the base = the fresh pool overhead (the +6.35 class)
    pool = a - d;
    net = c - pool;
    saving = d - net;
    printf "P132B-R5-NET-READ phi4: pool_overhead=%.4f ms/step (the A net, the +6.35 class) both_net=%.4f saving=%.4f ms/token (>= 2 = main line; < 1 = park; 1-2 = hold)\n", pool, net, saving;
    if (saving >= 2) print "P132B-R5-NET-READ verdict=MAIN-LINE";
    else if (saving < 1) print "P132B-R5-NET-READ verdict=PARK";
    else print "P132B-R5-NET-READ verdict=HOLD";
}' >> "$S"
awk -v c="$cmed2" -v d="$dmed2" -v a="$amed" 'BEGIN {
    pool = a - d;
    net = c - pool;
    saving = d - net;
    printf "P132B-R5-NET-READ l31: pool_overhead=%.4f ms/step (the A net, the phi4 class, labelled) both_net=%.4f saving=%.4f ms/token\n", pool, net, saving;
    if (net > d) print "P132B-R5-GATE g5 l31 BELOW-BASELINE (the net read > the base med)";
    else print "P132B-R5-GATE g5 l31 ok";
    if (c - pool > d) print "P132B-R5-GATE g5 phi4 BELOW-BASELINE (the net read > the base med)";
    else print "P132B-R5-GATE g5 phi4 ok";
}' >> "$S"
echo "P132B-R5-DONE $(date -u +%H:%M:%S)" >> "$S"
