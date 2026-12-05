#!/bin/bash
# t34XX-27BSEQ-COMBO (franky 12-02, helium GPU[0]): the SEQ X ROWSW COMBO A/B
# per the ruling (cloudy eQ9Mr_VWe0Za, the 03:5xZ order): the stack is CREDITED
# + mechanism-labeled (D1FIX +9.4% measured / warp +2.5% measured /
# instrumentation inert measured), so the combo = D1FIX-placement + seq + rowsw
# vehicle 8b7b65ae. The 72-77% HYPOTHESIS (the top rate upside on the decode
# line): arithmetic prediction = 45.73 (seq) x 1.1211 (the credited stack)
# = 51.27 t/s = 73.0% of 70.21. Arms (the exact env per arm):
#   ARM-SEQ  x4 = the 27B record template + MTP6_TAPE=seq (NO stack) - the
#                45.73 re-bench class re-stamped as the in-session seq control
#   ARM-COMBO x4 = SEQ + the full credited stack (T3298_CENSUS=1
#                T3298_CENSUS_D1FIX=1 MLX_G1_CENSUS=1
#                MLX_ROCM_QMV_ROWS_WARPS=8 - the 47.3 record-protocol env;
#                the census prints + G1_CENSUS = the ruled-inert members,
#                carried for the exact record-protocol match)
#   ARM-CTRL x4 = the 27B record template as-is (TAPES class, MTP6_TAPE unset,
#                NO stack) - the 42.2-42.4 stated-protocol baseline
# IDENTITY: vs the banked 272fc82b ledger (raw file md5 272fc82b41ab / content
# join fcf8460c02eb) + cross-arm: CTRL rounds 2-5 must be bit-identical to the
# banked; SEQ must fork at token 2 (the 478-flip class, deterministic); COMBO
# must be BIT-IDENTICAL to the SEQ stream (the stack is token-invisible per the
# ablation) - if combo forks from seq, the stack interacts with the seq
# trajectory = a named finding. pp face per arm (the knob-independence check).
# DPM auto, vehicle 8b7b65ae (the only lib with the QMV_ROWS_WARPS reader).
set -u
# Box interface (env; the repo carries no box paths - the 12-02
# no-personal-operational-info rule): COMBO_R results dir, COMBO_B the
# gauntlet harness dir, COMBO_D the tree dir (BENCH_PY home), COMBO_PY the
# vehicle venv python, COMBO_STAGE the vehicle stage, COMBO_P4 the p4096
# prompt, COMBO_M the 27B model dir, COMBO_BANKED the banked ctrl stream,
# COMBO_LOCK the GPU lock file, COMBO_ROCMROOT the rocmroot bundle,
# COMBO_HOME the vehicle user home. The per-arm cap (timeout -k 2 3600 in
# run_arm) is the wedge defense of record - the 12-02 m4gd wedge was an
# ad-hoc script that dropped it, not a template gap.
: "${COMBO_R:?COMBO_R unset - the results dir}"
: "${COMBO_B:?COMBO_B unset - the gauntlet harness dir}"
: "${COMBO_D:?COMBO_D unset - the tree dir (BENCH_PY home)}"
: "${COMBO_PY:?COMBO_PY unset - the vehicle venv python}"
: "${COMBO_STAGE:?COMBO_STAGE unset - the vehicle stage}"
: "${COMBO_P4:?COMBO_P4 unset - the p4096 prompt}"
: "${COMBO_M:?COMBO_M unset - the 27B model dir}"
: "${COMBO_BANKED:?COMBO_BANKED unset - the banked ctrl stream}"
: "${COMBO_LOCK:?COMBO_LOCK unset - the GPU lock file}"
: "${COMBO_ROCMROOT:?COMBO_ROCMROOT unset - the rocmroot bundle}"
: "${COMBO_HOME:?COMBO_HOME unset - the vehicle user home}"
R=$COMBO_R
B=$COMBO_B; D=$COMBO_D
PY=$COMBO_PY
STAGE=$COMBO_STAGE
P4=$COMBO_P4; M=$COMBO_M
BANKED=$COMBO_BANKED
LOCK=$COMBO_LOCK
RROOT=$COMBO_ROCMROOT
LOG=$R/seqcombo.log
CLK=$R/seqcombo-clock.log
mkdir -p "$R"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
md5ledger() { log "MD5-LEDGER[$1]:"; md5sum "$STAGE/mlx/lib/libmlx.so" "$B/wrap_mtp27b.py" "$D/t3298-k2arm-gate.py" "$B/qwen3_5_tree.py" "$P4" "$M/model.safetensors.index.json" "$BANKED" >> "$LOG" 2>&1; }

log "=== SEQCOMBO-START $(date -u +%FT%TZ) pid=$$"
md5ledger PRE
log "G0-READER: QMV_ROWS_WARPS in 8b7b65ae=$(strings "$STAGE/mlx/lib/libmlx.so" | grep -c MLX_ROCM_QMV_ROWS_WARPS) (expect 1)"
log "G0-D1FIX-READER: harness=$(grep -c 'T3298_CENSUS_D1FIX' $D/t3298-k2arm-gate.py) (expect 1)"
log "PRE-SMI:"
rocm-smi --showuse --showmemuse 2>/dev/null | grep "GPU\[" | tr -s " \t" " " >> "$LOG"
/usr/bin/free -g | awk '/Mem:/{print "hostmem_avail=" $7 "G"}' >> "$LOG"

if flock -n "$LOCK" -c true; then log "LOCK-CHECK FREE (flock -n probe)"; else log "LOCK-CHECK HELD by: $(fuser "$LOCK" 2>&1 | head -c 200)"; fi
exec 9>>"$LOCK"
NW=0
while ! flock -n 9; do
  log "LOCK-WAIT $(fuser "$LOCK" 2>&1 | head -c 120)"
  NW=$((NW+1)); if [ $NW -ge 180 ]; then log "LOCK-WAIT-TIMEOUT-30MIN-STOP"; exit 4; fi
  sleep 10
done
printf 'seqcombo franky hold pid=%s %s\n' "$$" "$(date -u +%FT%TZ)" > "$LOCK"
log "LOCK-HELD $LOCK (rewrote line) $(date -u +%FT%TZ)"
trap 'flock -u 9 2>/dev/null' EXIT

( while :; do
    echo "S $(date -u +%H:%M:%S)" >> "$CLK"
    rocm-smi --showmemuse --showclocks 2>/dev/null | grep "GPU\[0\]" | tr -s " \t" " " | sed "s/^/  /" >> "$CLK"
    sleep 5
  done ) &
SPID=$!
trap 'flock -u 9 2>/dev/null; kill $SPID 2>/dev/null' EXIT

ENVBASE="env -i PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin HOME=$COMBO_HOME TMPDIR=/var/tmp/mlxbench PYTHONPATH=$STAGE CPATH=$RROOT/opt/rocm-7.2.0/include ROCM_HOME=$RROOT/opt/rocm ROCM_PATH=$RROOT/opt/rocm HCC_AMDGPU_TARGET=gfx1201 HIP_VISIBLE_DEVICES=0 ROCBLASLT_DIR=$RROOT/../rocmbundle/rocblas/library LD_LIBRARY_PATH=$RROOT/usr/lib/x86_64-linux-gnu:$RROOT/opt/rocm-7.2.0/lib"

run_arm() { # $1=label $2=rounds $3=mtplevel $4=extraenv (fully named)
  local tag=$1 rounds=$2 mtp=$3 extra=$4
  local L2=$R/$1.log
  rm -f "$L2"
  log "ARM-$1 START mtp=$mtp rounds=$rounds extra=[$extra] $(date -u +%FT%TZ)"
  log "ENV-VERBATIM-$1 T3298_PREWARM=1 T3298_ROUNDS=$rounds T3298_CLEAR_BEFORE_DECODE=1 T3298_CHUNK_SIZE=512 MLX_MTP=$mtp MTP6_PREFILL_FILL=1 MTP_4BIT=1 MTP_MAX_TOKENS=256 MTP6_DRAFT_HEAD=bf16 MTP6_HEAD_H=postnorm MLX_ROCM_SDPA_S4VA=1 $extra"
  $ENVBASE \
    T3298_PREWARM=1 T3298_ROUNDS=$rounds T3298_CLEAR_BEFORE_DECODE=1 T3298_CHUNK_SIZE=512 \
    MLX_MTP=$mtp MTP6_PREFILL_FILL=1 MTP_4BIT=1 MTP_MAX_TOKENS=256 \
    MTP6_DRAFT_HEAD=bf16 MTP6_HEAD_H=postnorm MLX_ROCM_SDPA_S4VA=1 $extra \
    MTP_MODEL="$M" MTP6_PROMPT="$(cat "$P4")" \
    TREE_Q5="$B/qwen3_5_tree.py" BENCH_PY="$D/t3298-k2arm-gate.py" \
    timeout -k 2 3600 $PY $B/wrap_mtp27b.py > "$L2" 2>&1
  local rc=$?
  log "ARM-$1 rc=$rc $(date -u +%FT%TZ)"
  grep -E "T3298-PREFILL|T3298-ROUND|WRAP|INJECT_OK|t4r|Traceback|launch failed|Memory Fault" "$L2" | sed 's/^/  /' | tee -a "$LOG"
  rm -f "$R/$1_"*.txt
  awk -v p="$R/$1_" "/^ALLTOKS:/{n++; print > (p n \".txt\"); close(p n \".txt\")}" "$L2"
  md5sum "$R/$1_"*.txt 2>/dev/null | tee -a "$LOG"
  return $rc
}

run_arm SEQ 4 4 "MTP6_TAPE=seq" || log "SEQ-RC-FAIL"
sleep 25
run_arm COMBO 4 4 "MTP6_TAPE=seq T3298_CENSUS=1 T3298_CENSUS_D1FIX=1 MLX_G1_CENSUS=1 MLX_ROCM_QMV_ROWS_WARPS=8" || log "COMBO-RC-FAIL"
sleep 25
run_arm CTRL 4 4 "" || log "CTRL-RC-FAIL"

kill $SPID 2>/dev/null; wait $SPID 2>/dev/null
log "CLOCK-MAX: $(grep -oE 'sclk clock level: [0-9]+: \([0-9]+Mhz\)' "$CLK" | sed 's/.*[(]\([0-9]*\)Mhz)/\1/' | sort -n | tail -1) MHz (DPM auto)"
log "EXIT-SMI:"
rocm-smi --showuse --showmemuse 2>/dev/null | grep "GPU\[" | tr -s " \t" " " >> "$LOG"

python3 - "$R" >> "$LOG" 2>&1 << 'PYEOF'
import hashlib, os, re, sys
R = sys.argv[1]
BANKED = open("/var/tmp/t34XX-l3e-rowsw/armAB3_2.txt").read().split()
bm = hashlib.md5(" ".join(BANKED).encode()).hexdigest()
bf = hashlib.md5(open("/var/tmp/t34XX-l3e-rowsw/armAB3_2.txt","rb").read()).hexdigest()
def rounds(tag):
    try:
        t = open(os.path.join(R, tag + ".log")).read()
    except OSError:
        return [], []
    rs = [m for m in re.finditer(r"T3298-ROUND=(\d+) PREWARM=(\d+) MTP=(\d) LOAD=([0-9.]+) GEN=([0-9.]+) TOKS=(\d+) TOKS_S=([0-9.]+) VERIFIES=(\d+) D1ACC=(\d+) D2ACC=(\d+) D3ACC=(\d+) D1PCT=([0-9.]+) D2PCT=([0-9.]+) D3PCT=([0-9.]+) TOK_PER_STEP=([0-9.]+)", t) if m.group(2) == "0"]
    pp = re.findall(r"T3298-PREFILL chunked=(\d+) ([0-9.]+)s pp=([0-9.]+) t/s", t)
    return rs, pp
def med(xs):
    xs = sorted(xs); n = len(xs)
    if n == 0: return None
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2
def files(tag):
    out, i = [], 1
    while os.path.exists(os.path.join(R, "%s_%d.txt" % (tag, i))):
        out.append(hashlib.md5(open(os.path.join(R, "%s_%d.txt" % (tag, i)), "rb").read()).hexdigest()[:12])
        i += 1
    return out
print("=== SEQCOMBO-FACE ===", flush=True)
print("BANKED 272fc82b content-md5=%s raw-md5=%s nbanks=%d" % (bm[:12], bf[:12], len(BANKED)), flush=True)
res = {}
for tag in ("SEQ", "COMBO", "CTRL"):
    rs, pp = rounds(tag)
    tps = [float(m.group(7)) for m in rs]
    tpk = [float(m.group(15)) for m in rs]
    pps = [float(x[2]) for x in pp if x[0] == "1"]
    fs = files(tag)
    m = med(tps)
    res[tag] = (m, fs)
    print("ARM-%s rounds=4 gen_tps=[%s] MEDIAN=%s vs70.21=%s TPK_MED=%s pp_median=%s streams=%s" % (
        tag, " ".join("%.2f" % x for x in tps),
        ("%.2f" % m) if m else "UNDEFINED",
        ("%.1f%%" % (m / 70.21 * 100.0)) if m else "UNDEFINED",
        ("%.3f" % med(tpk)) if tpk else "UNDEFINED",
        ("%.1f" % med(pps)) if pps else "UNDEFINED",
        " ".join(fs)), flush=True)
# identity: CTRL vs banked (expect 272fc82b raw-md5 on rounds 2-5)
cfs = res["CTRL"][1]
print("IDENTITY CTRL vs BANKED raw-md5: rounds 2-5 match=%d/4 (expect 4/4 - the TAPES stated protocol)" % sum(1 for s in cfs[1:5] if s == bf[:12]), flush=True)
# identity: COMBO vs SEQ stream (expect bit-identical - the stack is token-invisible)
sfs, ofs = res["SEQ"][1], res["COMBO"][1]
if sfs and ofs:
    n = min(len(sfs), len(ofs))
    print("IDENTITY COMBO vs SEQ: %d/%d stream-pairs bit-identical (expect all - if any fork, the stack interacts with the seq trajectory = a named finding)" % (sum(1 for i in range(n) if sfs[i] == ofs[i]), n), flush=True)
# the arithmetic prediction
m_seq, m_combo = res["SEQ"][0], res["COMBO"][0]
if m_seq and m_combo:
    print("RULING-INPUT: seq=%s combo=%s (%.1f%% of 70.21) ctrl=%s | the arithmetic prediction combo = %.2f x 1.1211 = %.2f (73.0%%) | the 72-77%% HYPOTHESIS band = 50.55-54.06 t/s | combo/seq ratio = %.4f (expect ~1.1211 if the stack multiplies on the seq class; the seq re-bench +7.8%% was stack-free, so the ratio tests the interaction)" % (
        "%.2f" % m_seq, "%.2f" % m_combo, m_combo / 70.21 * 100.0,
        ("%.2f" % res["CTRL"][0]) if res["CTRL"][0] else "UNDEFINED",
        m_seq, m_seq * 1.1211,
        m_combo / m_seq), flush=True)
PYEOF

md5ledger POST
log "LOCK-RELEASED-VERIFIED $(flock -n $LOCK -c 'echo FREE' 2>/dev/null) $(date -u +%FT%TZ)"
log "=== SEQCOMBO-DONE $(date -u +%FT%TZ)"
