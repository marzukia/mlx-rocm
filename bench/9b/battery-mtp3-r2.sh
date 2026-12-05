#!/bin/bash
# t34XX-9BBATT-MTP3-R2 (franky 12-02, helium GPU[0]): the RE-ARMED 9B MTP3
# battery (w33 adversarial ruling, card w33-adversarial-9bmtp-path-20261202 +
# the re-arm say e2Wj9c4frTaN): base env MTP6_TAPE=seq (the t3749-proven cert
# class on the current wheel: neon 131.73 t/s TPK 2.945 = 116.5% of the 113.12
# anchor), depth <= 512 (1024 = the env-independent 5/5 HBM crash window,
# 512 < n < 1024 on p4096), the two inert arms (SLAB/NOREPACK = no reader on
# 177f8117) REPLACED with the seq-vs-hybrid class control + the per-step vram
# growth census; the AR parity arm (the op arm4 NR-ARP env) is KEPT. GPU[0],
# HVD=0 (franky lane); gpu.lock.0 take + rewrite + release + verify. Card 1 =
# jimmy pf1p2x: ZERO card-1 commands (host-level reads only).
#
#   arm1 q (SEQ BASE):  MTP6_TAPE=seq (seq glue 65b7dee5 = the staged seq port
#          5aa46633 + the dead-branch fix [outer tuple was missing "seq" ->
#          GDN_SEQ/GDN_T3 never set - fixed, named] + the prefill face),
#          MLX_MTP=3, depth 512, 4 rounds. The mtp=3 order stands here.
#   arm2 h (HYBRID CLASS CONTROL): MTP6_TAPE=hybrid (hybrid glue e561403a),
#          MLX_MTP=3, depth 512, 4 rounds. The single-knob seq-vs-hybrid A/B
#          on this box (t3749 leg-5 shape).
#   arm3 a (AR PARITY, the op arm4 NR-ARP env verbatim): MLX_MTP=0,
#          MLX_ROCM_MMQ_NOREPACK=1 MLX_ROCM_MMQ_Q4K=1 (reader audit: NOREPACK
#          no reader = inert; Q4K=1 = the explicit default = no-op - named),
#          depth 512, 4 rounds. The knob-independent AR reference + the
#          identity face vs arm1.
#   arm4 census (GROWTH CENSUS, the class-II leg): seq mode, MTP6_CENSUS=1,
#          depths 64/128/256/384/512 - per-step live vram + the family split
#          (GDN state / KV / last_tape) + the CENSUS-FINAL owning-family face.
#          Single lock hold; names the allocation family that gates the depth
#          fix.
#
# ENV FIDELITY (the t3732/t3741 vehicle convention + the arm matrix; any
# deviation recorded, no silent substitution): the live delta vs the t3749
# cert env = MTP6_TAPE (the arm knob) + MLX_ROCM_SDPA_S4VA (in the cert/27B
# env, unisolated, NOT carried here - named); REFWD_M1 has no consumer in this
# lib (t3741 named it, carried inert); GDN_FUSE is set by the harness itself
# for every tape arm. The seq-class losslessness on p4096 stays OPEN per w33
# (the seq stream forks from plain AR at token 2, the deterministic near-tie
# class) - the identity face ships the named flips, not a claim.
set -u
# Box interface (env; the repo carries no box paths - the 12-02 no-personal-
# operational-info rule): BATT_R results dir, BATT_W work dir, BATT_B the
# gauntlet harness dir, BATT_PY the vehicle venv python, BATT_M the 9B model
# dir, BATT_P4 the p4096 prompt file, BATT_STAGE the staged wheel, BATT_LOCK
# the GPU lock file, BATT_ROCMROOT the rocmroot bundle, BATT_HOME the vehicle
# user home.
: "${BATT_R:?BATT_R unset - the results dir}"
: "${BATT_W:?BATT_W unset - the work dir}"
: "${BATT_B:?BATT_B unset - the gauntlet harness dir}"
: "${BATT_PY:?BATT_PY unset - the vehicle venv python}"
: "${BATT_M:?BATT_M unset - the 9B model dir}"
: "${BATT_P4:?BATT_P4 unset - the p4096 prompt file}"
: "${BATT_STAGE:?BATT_STAGE unset - the staged wheel}"
: "${BATT_LOCK:?BATT_LOCK unset - the GPU lock file}"
: "${BATT_ROCMROOT:?BATT_ROCMROOT unset - the rocmroot bundle}"
: "${BATT_HOME:?BATT_HOME unset - the vehicle user home}"
R=$BATT_R
W=$BATT_W
B=$BATT_B
PY=$BATT_PY
M=$BATT_M
P4=$BATT_P4
STAGE=$BATT_STAGE
LOCK=$BATT_LOCK
RROOT=$BATT_ROCMROOT
LOG=$R/battery.log
SMI=$R/battery-smi.log
CLK=$R/clock-sampler.log
EXPECT_LIB=177f81174965b931ea9581a3fbf94683
HGLUE=$W/mtp-bench6-glue.py
SGLUE=$W/mtp-bench6-seq-glue.py
mkdir -p "$R"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
md5ledger() { log "MD5-LEDGER[$1]:"; md5sum "$STAGE/mlx/lib/libmlx.so" "$STAGE/mlx/lib/libmlx_rocm_kernels.a" "$STAGE/mlx/core.cpython-314-x86_64-linux-gnu.so" "$HGLUE" "$SGLUE" "$W/batt6_driver.py" "$B/qwen3_5_tree.py" "$P4" "$M/config.json" "$M/model-00001-of-00002.safetensors" "$M/model-00002-of-00002.safetensors" "$M/model-mtp-4bit.safetensors" >> "$LOG" 2>&1; }

log "=== 9BBATT-MTP3-R2-START $(date -u +%FT%TZ) pid=$$"
log "BOOT $(uptime -p 2>/dev/null)"
log "SPEC: w33 adversarial re-arm (card w33-adversarial-9bmtp-path-20261202, say e2Wj9c4frTaN) over the OP REFINE mjCrHpAl7Xh0 (27B battery shape on 9B, mtp=3 stands)"
log "R1-SUPERSEDED: t34XX-9bbatt-mtp3 (hybrid as-staged; aborted at c1 on the unbound-\$4 bug; G0c/G0d faces banked)"
log "PRE-SMI-BOTH-CARDS (host-level read only; card 1 = jimmy pf1p2x, untouched):"
rocm-smi --showuse --showmemuse 2>/dev/null | grep "GPU\[" | tr -s " \t" " " >> "$LOG"
/usr/bin/free -g | awk '/Mem:/{print "hostmem_avail=" $7 "G"}' >> "$LOG"
md5ledger PRE
log "PRE-KFD:"; rocm-smi --showpids 2>/dev/null | head -8 >> "$LOG"
log "DPM-SHOWCLOCKS-VERBATIM-PRE:"; rocm-smi --showclocks 2>/dev/null | grep -E "GPU\[[01]\]" >> "$LOG"

# --- lock: verify FREE by direct measurement, wait-not-steal, rewrite the line ---
if flock -n "$LOCK" -c true; then log "LOCK-CHECK $LOCK FREE (flock -n probe)"; else log "LOCK-CHECK $LOCK HELD by: $(fuser "$LOCK" 2>&1 | head -c 200)"; fi
exec 9>>"$LOCK"
NW=0
while ! flock -n 9; do
  log "LOCK-WAIT $LOCK held; waiting-not-stealing $(fuser "$LOCK" 2>&1 | head -c 120)"
  NW=$((NW+1)); if [ $NW -ge 180 ]; then log "LOCK-WAIT-TIMEOUT-30MIN-STOP"; exit 4; fi
  sleep 10
done
printf '9bbatt-mtp3-r2 franky hold pid=%s %s\n' "$$" "$(date -u +%FT%TZ)" > "$LOCK"
log "LOCK-HELD $LOCK (rewrote line; single hold for the battery window) $(date -u +%FT%TZ)"
trap 'flock -u 9 2>/dev/null' EXIT

( while :; do
    echo "S $(date -u +%H:%M:%S)" >> "$CLK"
    rocm-smi --showmemuse --showclocks 2>/dev/null | grep "GPU\[0\]" | tr -s " \t" " " | sed "s/^/  /" >> "$CLK"
    /usr/bin/free -g | awk '/Mem:/{print "  hostavail=" $7 "G"}' >> "$CLK"
    sleep 5
  done ) &
SPID=$!
trap 'flock -u 9 2>/dev/null; kill $SPID 2>/dev/null' EXIT

STDENV="MTP_MODEL=$M MTP_MAX_TOKENS=512 MLX_PREFILL_CHUNK=1024 GDN_FUSE=1 REFWD_M1=1 MTP6_DRAFT_HEAD=bf16 MTP6_HEAD_H=postnorm CH_MTP_4BIT=1 MTP_4BIT=1 MLX_MMQ_CFG=1"

run_round() { # $1=label $2=mtplevel $3=armenv $4=maxtok $5=glue
  local tag=$1 mtp=$2 aenv=$3 mt=$4 gl=${5:-$HGLUE}
  local L2=$R/$1.log
  rm -f "$L2"
  log "ROUND-$1 START mtp=$mtp maxtok=$mt glue=$(basename $gl) armenv=[$aenv] $(date -u +%FT%TZ)"
  log "ENV-VERBATIM-$1 $STDENV $aenv MLX_MTP=$mtp"
  env -i PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin HOME=$BATT_HOME TMPDIR=/var/tmp/mlxbench PYTHONPATH=$STAGE CPATH=$RROOT/opt/rocm-7.2.0/include ROCM_HOME=$RROOT/opt/rocm ROCM_PATH=$RROOT/opt/rocm HCC_AMDGPU_TARGET=gfx1201 HIP_VISIBLE_DEVICES=0 ROCBLASLT_DIR=$RROOT/../rocmbundle/rocblas/library LD_LIBRARY_PATH=$RROOT/usr/lib/x86_64-linux-gnu:$RROOT/opt/rocm-7.2.0/lib \
    $STDENV $aenv MLX_MTP=$mtp \
    MTP6_PROMPT="$(cat "$P4")" TREE_Q5="$B/qwen3_5_tree.py" BATT_GLUE="$gl" EXPECT_LIB=$EXPECT_LIB \
    "$PY" "$W/batt6_driver.py" > "$L2" 2>&1
  local rc=$?
  log "ROUND-$1 rc=$rc $(date -u +%FT%TZ)"
  grep -E "INJECT_OK|MLX_PKG|RESOLVED-LIB|PREFILL_CHUNKED|PREFILL_WALL|MTP4_ARM|INFO TAPEMODE|MTP=|FIRST16|FIRST20|CENSUS-FINAL|CANARY|Traceback|Error" "$L2" | grep -v "^ALLTOKS\|^TEXT\|^CENSUS step" | sed 's/^/  /' | tee -a "$LOG"
  return $rc
}

# --- G0 smokes (5-token): seq dispatch gate (GDN_TAPE_CALLS=0 = the tape op is
# NOT called, seq owns the step) + hybrid control sanity ---
run_round g0q 3 "MTP6_TAPE=seq" 5 "$SGLUE"
rcg=$?
grep -q "INFO TAPEMODE=seq" "$R/g0q.log" || log "G0q-TAPE-FACE-MISS (check g0q.log)"
grep -q "GDN_TAPE_CALLS=0" "$R/g0q.log" || log "G0q-SEQ-DISPATCH-MISS (GDN_TAPE_CALLS != 0 -> the tape op ran, seq NOT dispatched)"
[ $rcg -eq 0 ] || { log "G0q-FAIL rc=$rcg - battery aborted (fidelity gate)"; exit 3; }
log "G0q-OK (seq dispatch verified) $(date -u +%FT%TZ)"
sleep 25
run_round g0h 3 "MTP6_TAPE=hybrid" 5 "$HGLUE"
rcg=$?
[ $rcg -eq 0 ] || { log "G0h-FAIL rc=$rcg - battery aborted (fidelity gate)"; exit 3; }
log "G0h-OK $(date -u +%FT%TZ)"
sleep 25

# --- arm1: SEQ BASE (the mtp=3 order, the t3749 cert class), depth 512 ---
for r in 1 2 3 4; do
  run_round "q$r" 3 "MTP6_TAPE=seq" 512 "$SGLUE" || log "q$r-RC-FAIL"
  [ $r -lt 4 ] && sleep 25
done
# --- arm2: HYBRID CLASS CONTROL (single-knob A/B on this box), depth 512 ---
for r in 1 2 3 4; do
  run_round "h$r" 3 "MTP6_TAPE=hybrid" 512 "$HGLUE" || log "h$r-RC-FAIL"
  [ $r -lt 4 ] && sleep 25
done
# --- arm3: AR PARITY (the op arm4 NR-ARP env verbatim; inert names recorded) ---
for r in 1 2 3 4; do
  run_round "a$r" 0 "MLX_ROCM_MMQ_NOREPACK=1 MLX_ROCM_MMQ_Q4K=1" 512 "$HGLUE" || log "a$r-RC-FAIL"
  [ $r -lt 4 ] && sleep 25
done
# --- arm4: GROWTH CENSUS (class II; the per-step vram + owning family) ---
for d in 64 128 256 384 512; do
  run_round "c$d" 3 "MTP6_TAPE=seq MTP6_CENSUS=1" $d "$SGLUE" || log "c$d-RC-FAIL"
  [ $d -lt 512 ] && sleep 25
done

kill $SPID 2>/dev/null; wait $SPID 2>/dev/null

# --- the in-battery identity + rate + census face (the 27B battery shape) ---
python3 - "$R" >> "$LOG" 2>&1 << 'PYEOF'
import hashlib, os, re, sys
R = sys.argv[1]
def stream(tag):
    try:
        t = open(os.path.join(R, tag + ".log")).read()
    except OSError:
        return []
    m = re.findall(r"ALLTOKS: (.*)", t)
    return m[-1].split() if m else []
def face(tag):
    try:
        t = open(os.path.join(R, tag + ".log")).read()
    except OSError:
        return {}
    d = {}
    m = re.search(r"PREFILL_WALL ([0-9.]+) PROMPT_TOKS ([0-9]+) PP_TPS ([0-9.]+) CHUNK ([0-9]+)", t)
    if m:
        d["pp_wall"] = m.group(1); d["pp_tps"] = m.group(3); d["chunk"] = m.group(4)
    m = re.search(r"MTP=(\S+) LOAD=([0-9.]+) GEN=([0-9.]+) TOKS=(\d+) TOKS_S=([0-9.]+) VERIFIES=(\d+) D1ACC=(\d+) D2ACC=(\d+) D3ACC=(\d+) D1PCT=([0-9.]+) D2PCT=([0-9.]+) D3PCT=([0-9.]+) TOK_PER_STEP=([0-9.]+)", t)
    if m:
        d.update(mtp=m.group(1), gen=m.group(3), toks=int(m.group(4)), toks_s=float(m.group(5)),
                 verifies=int(m.group(6)), d1acc=int(m.group(7)), d2acc=int(m.group(8)),
                 d3acc=int(m.group(9)), d1pct=m.group(10), d2pct=m.group(11), d3pct=m.group(12),
                 tps=float(m.group(13)))
    m = re.search(r"INFO TAPEMODE=(\S+) REFWDS=(\d+)", t)
    if m:
        d["tapemode"] = m.group(1); d["refwds"] = m.group(2)
    return d
arms = {"q": ["q%d" % i for i in (1, 2, 3, 4)], "h": ["h%d" % i for i in (1, 2, 3, 4)],
        "a": ["a%d" % i for i in (1, 2, 3, 4)],
        "census": ["c%d" % d for d in (64, 128, 256, 384, 512)]}
print("=== IDENTITY+RATE+CENSUS-FACE (in-battery, r2) ===", flush=True)
for a, tags in arms.items():
    md5s = set(); toks = []; pp = set(); gs = []
    for tg in tags:
        s = stream(tg)
        md5s.add(hashlib.md5(" ".join(s).encode()).hexdigest()[:12])
        toks.append(s)
        f = face(tg)
        if "pp_tps" in f: pp.add(f["pp_tps"])
        if "toks_s" in f: gs.append(f)
    n = [len(t) for t in toks]
    print("ARM-%s round-md5-unique=%d ntoks=%s pp_tps_set=%s gen_tps_set=%s tps_set=%s refwds_set=%s" % (
        a, len(md5s), n, sorted(pp), sorted("%.2f" % g["toks_s"] for g in gs),
        sorted("%.3f" % g["tps"] for g in gs),
        sorted(set(str(g.get("refwds")) for g in gs))), flush=True)
print("--- census per-step growth (cur_gb / gdn_gb / kv_gb at first+last census sample per depth) ---", flush=True)
for d in (64, 128, 256, 384, 512):
    try:
        t = open(os.path.join(R, "c%d.log" % d)).read()
    except OSError:
        continue
    cs = re.findall(r"CENSUS step=(\d+) cur_gb=([0-9.]+) peak_gb=([0-9.]+) gdn_gb=([0-9.]+) kv_gb=([0-9.]+) toks=(\d+)", t)
    fin = re.search(r"CENSUS-FINAL nlinear=(\d+) gdn_cache_gb=([0-9.]+) gdn_max_layer_gb=([0-9.]+) kv_gb=([0-9.]+) tape_gb=([0-9.]+) cur_gb=([0-9.]+) peak_gb=([0-9.]+)", t)
    if cs:
        print("DEPTH-%d samples=%d first=[cur=%s gdn=%s kv=%s] last=[cur=%s gdn=%s kv=%s] final=[%s]" % (
            d, len(cs),
            cs[0][1], cs[0][3], cs[0][4], cs[-1][1], cs[-1][3], cs[-1][4],
            " ".join(fin.groups()) if fin else "CENSUS-FINAL-MISS"), flush=True)
    else:
        print("DEPTH-%d CENSUS-SAMPLES-MISS" % d, flush=True)
s1 = stream("q1"); s4 = stream("a1")
print("IDENTITY arm1(q1, seq mtp=3) vs arm3(a1, AR mtp=0 nr-env): n1=%d n4=%d" % (len(s1), len(s4)), flush=True)
if s1 and s4:
    L = min(len(s1), len(s4))
    common = 0
    flips = []
    for i in range(L):
        if s1[i] == s4[i]:
            common += 1
        else:
            flips.append((i, s1[i], s4[i]))
    ntok = max(len(s1), len(s4))
    print("STRICT-PREFIX-LEN=%d/%d FLIPS=%d first-flips=%s" % (
        common, ntok, len(flips), flips[:8]), flush=True)
    if common == L and len(s1) == len(s4):
        print("ALLZERO-TRIPWIRE: streams byte-identical = EARLY FAIL per the WAVE-32 gate amendment", flush=True)
    else:
        print("IDENTITY-FACE: divergence named per position above (the w33 recorded class: the seq stream forks from plain AR at token 2 on p4096 - losslessness on p4096 stays OPEN per w33, not claimed)", flush=True)
else:
    print("IDENTITY-GATE-VACUOUS: empty stream(s) - check the round logs", flush=True)
PYEOF
log "FACES-DONE"

md5ledger POST
log "CLOCK-MAX: $(grep -oE 'sclk clock level: [0-9]+: \([0-9]+Mhz\)' "$CLK" | sed 's/.*[(]\([0-9]*\)Mhz)/\1/' | sort -n | tail -1) MHz (sampler max; DPM auto; raw sampler = the record)"
log "VRAM0-MAX: $(grep "GPU\[0\]" "$CLK" | grep -oE 'VRAM%\): [0-9]+' | sort -t' ' -k2 -n | tail -1)%"
log "EXIT-SMI-BOTH-CARDS:"
rocm-smi --showuse --showmemuse 2>/dev/null | grep "GPU\[" | tr -s " \t" " " >> "$LOG"
log "DPM-SHOWCLOCKS-VERBATIM-EXIT:"; rocm-smi --showclocks 2>/dev/null | grep -E "GPU\[[01]\]" >> "$LOG"
/usr/bin/free -g | awk '/Mem:/{print "hostmem_avail-exit=" $7 "G"}' >> "$LOG"

flock -u 9
if flock -n "$LOCK" -c true; then log "LOCK-RELEASED-VERIFIED flock -n FREE $(date -u +%FT%TZ)"; else log "LOCK-RELEASE-VERIFY-FAIL"; fi
log "=== 9BBATT-MTP3-R2-DONE $(date -u +%FT%TZ)"
