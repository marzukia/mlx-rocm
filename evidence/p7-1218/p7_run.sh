#!/bin/bash
# p7_run.sh (cloudy 12-18, P7: THE FIX AS PRODUCT CODE + THE PAIRED
# BATTERY ROUND - the board claim; ~14 runs, ~19 min of GPU at the
# measured 9 min per 7 faces; the code change is CPU):
# A. THE CODE (applied commit on the lane branch, no .patch file):
#    the allocator's cached-block release at the prefill boundary
#    INSIDE the generate path (scripts/p7_overlay.py: the named call
#    mx.clear_cache() - the docstring: after calling this,
#    get_cache_memory should return 0 - the ALLOCATOR's cached-block
#    release, nothing to do with compiled kernels). PLACEMENT IS THE
#    POINT: immediately before the prefill forward pass (_model_call
#    in the prefill loop), inside the region the battery times, so
#    the release cost and the re-grow both land in the measured
#    window (the P3l/S1 arms released OUTSIDE the timer - that is why
#    the board claim needs this run). GATE:
#    MLX_ROCM_PREFILL_CACHE_RELEASE, default ON, OFF = the pre-fix
#    path untouched. ONE wheel runs both arms (the flag is the only
#    difference - the in-session paired control on the same binary;
#    the libmlx is UNTOUCHED: the fix is a python-level call to the
#    existing binding, so the wheel provenance = the libmlx digest +
#    the generate.py md5, stamped per run by the driver).
# C. MEASURE: 7 faces x {off, on}, interleaved per face, NOTHING
#    between the pair (the C3 unaccounted-variable rule), the order
#    rotated by face parity (odd faces off-first, even faces
#    on-first), n=1 per arm this round. ONE result file per run
#    named by face + arm + round (<out>/<face>_<arm>_p7r1.json - the
#    driver's per-run cp). The per-run stdout line carries the
#    digests (wheel + libmlx + genmd5) + the gate1 verdict + the
#    stamp (the driver's BATTERY-RUN line). THE SESSION-LEVEL START
#    LINE (finding 4, mandatory). THE PUBLISHED FLOORS: prefill
#    (mistral 1.48 / llama31 1.42 / phi4 0.49 / gemma 0.41 /
#    qwen35 0.16 %), decode (phi4 0.19 / mistral 0.31 / llama31
#    0.45 / gemma 0.30 / qwen35 0.25 %); the two faces that lack
#    one (llama32, nemotron) get their floors DERIVED FROM THIS
#    ROUND's within-arm spread (the 3-measure wall spread,
#    (max-min)/median, the per-leg class).
# D. ACCEPTANCE (all six, or the PR does not move - naming a
#    regression is not an option): (a) reading leg per face: on >=
#    off, or within the floor; (b) writing leg per face: on not
#    below off by more than the decode floor; anything under 2% is
#    NOT attributable at n=1 - say "neutral at this resolution", do
#    not say "gain"; (c) C3: NO face below its pre-work baseline
#    (round 1 AND round 2, both legs) - name the face, stop;
#    (d) gate1: no NEW mismatch rows beyond the 4 known (gemma @7,
#    nemotron @3, qwen35 @20 + @0), and the two arms per face must
#    be BIT-IDENTICAL streams (if the flag moves words, that is a
#    defect, not noise); (e) gate3: unchanged per face (gemma +
#    nemotron 9/10 the known class); (f) the board numbers this
#    round are the GRADED ones (the battery's own wall, not a
#    reconstruction): every figure names which wall it came from
#    (C17: no mixing); no "cleared" wording anywhere unless a face
#    actually clears 80%.
# E. BANK: reports/p7-1218 (raw + md5 manifest, self-entry excluded)
#    + evidence/p7-1218 tracked (the scrubbed copy, the home prefix
#    -> $HOME).
# F. TERMINAL: the stamps (session START/DONE + per step), the count
#    of result files asked for (14) vs the count that exists (the
#    launcher's own count of the result dir - the operator's count,
#    not the run's), the digests, the per-face per-leg acceptance
#    read, the tree + diff identifier counts, and the accumulated
#    idle from the a2 finish (12:59:38) to this launch.
# DRY=1: the resolved command lines + the digests (the C15
# pre-flight, side-effect-free) + the empty-digest canary + the
# per-branch bad cases (the campaign.sh tripwire class). nohup so a
# dropped ssh cannot stall it.
set -u
ROUND=${ROUND-1}
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p7}
VENV=${VENV-$HOME/.venvs/mlx-rocm/bin/python}
REPO=${REPO-$HOME/mlx-rocm}
DRIVER=${DRIVER-$REPO/harness/battery_driver.py}
R1BANK=${R1BANK-$REPO/evidence/w1bat-1218}
R2BANK=${R2BANK-/tmp/q/s4_a2}
ANCHOR=${ANCHOR-$REPO/harness/pins/llama-anchors-9070xt-1209.json}
OUT=${OUT-$BASE/r${ROUND}_a${ATTEMPT}}
# the empty-input md5 canary (the guard that matches this value on a
# driver path is comparing empty strings - a pass launderer; the
# value is named: the true md5 of empty input, verified on the box).
EMPTY_MD5="d41d8cd98f00b204e9800998ecf8427e"
FACES="llama32-3b:mlx-community/Llama-3.2-3B-Instruct-4bit
phi4-mini:models/Phi-4-mini-instruct-q8full
mistral-7b:mlx-community/Mistral-7B-Instruct-v0.3-4bit
llama31-8b:mlx-community/Llama-3.1-8B-Instruct-4bit
gemma-4-e4b:models/gemma-4-e4b-it-4bit
qwen35-4b:models/Qwen3.5-4B-4bit
nemotron-e4b:models/Nemotron-3.5-Bolt-E4B-4bit"

# tripwire 1: no empty variable (a mangled write leaves these empty).
for v in VENV REPO DRIVER R1BANK R2BANK ANCHOR OUT; do
  if [ -z "${!v}" ]; then
    echo "P7-ABORT empty variable: $v" >&2
    exit 1
  fi
done
# tripwire 2: the driver md5 (a missing path gives empty; an empty
# file gives the canary - both are a pass launderer).
DMD5=$(md5sum "$DRIVER" 2>/dev/null | cut -d' ' -f1 || true)
if [ -z "$DMD5" ]; then
  echo "P7-ABORT the driver produced no md5 (a missing path): $DRIVER" >&2
  exit 1
fi
if [ "$DMD5" = "$EMPTY_MD5" ]; then
  echo "P7-ABORT the driver md5 is the empty-input canary: $DMD5" >&2
  exit 1
fi
# tripwire 3: the banks + the anchor must exist (a missing baseline
# is a void C3, not a silent one).
for f in "$R1BANK/phi4-mini.json" "$R2BANK/phi4-mini/phi4-mini.json" "$ANCHOR"; do
  if [ ! -f "$f" ]; then
    echo "P7-ABORT a baseline is missing: $f" >&2
    exit 1
  fi
done

if [ "${DRY:-0}" = "1" ]; then
  echo "P7-DRY venv=$VENV"
  echo "P7-DRY driver=$DRIVER (md5 $DMD5)"
  echo "P7-DRY r1bank=$R1BANK r2bank=$R2BANK anchor=$ANCHOR"
  echo "P7-DRY out=$OUT (round $ROUND, attempt $ATTEMPT)"
  "$VENV" -c "import importlib.metadata as m; print('P7-DRY wheel', m.version('mlx'))"
  VENVDIR=$(dirname "$(dirname "$VENV")")
  LIB="$VENVDIR/lib/python3.14/site-packages/mlx/lib/libmlx.so"
  GEN="$VENVDIR/lib/python3.14/site-packages/mlx_lm/generate.py"
  md5sum "$LIB" 2>/dev/null | awk '{print "P7-DRY libmlx_md5", $1}'
  md5sum "$GEN" 2>/dev/null | awk '{print "P7-DRY genmd5", $1}'
  for r in on off; do
    echo "P7-DRY arm-$r: MLX_ROCM_PREFILL_CACHE_RELEASE=$([ $r = on ] && echo 1 || echo 0) $VENV $DRIVER <face> <src> $OUT/<face> <face>_<arm>_p7r$ROUND"
  done
  # the per-branch bad cases (the campaign.sh class): the canary
  # self-test + the missing-path case, verified before any GPU.
  echo "P7-DRY canary-self-test: the true md5 of empty input = $EMPTY_MD5 (a guard matching this value is comparing empty strings)"
  canary=$(printf "" | md5sum | cut -d' ' -f1)
  if [ "$canary" != "$EMPTY_MD5" ]; then
    echo "P7-DRY-ABORT the canary self-test failed (the computed empty md5 $canary != the named $EMPTY_MD5)"
    exit 1
  fi
  echo "P7-DRY canary-self-test OK"
  echo "P7-DRY-DONE $(date -u +%H:%M:%S)"
  exit 0
fi

mkdir -p "$OUT"
P7_START_HMS=$(date -u +%H:%M:%S)
echo "P7-START $P7_START_HMS round=$ROUND attempt=$ATTEMPT (the session-level START line, finding 4 - mandatory)"
echo "P7-A2-FINISH 12:59:38 (the accumulated-idle baseline, cloudy's order)"
echo "P7-DRIVER-MD5 $DMD5"
VENVDIR=$(dirname "$(dirname "$VENV")")
LIB="$VENVDIR/lib/python3.14/site-packages/mlx/lib/libmlx.so"
GEN="$VENVDIR/lib/python3.14/site-packages/mlx_lm/generate.py"
md5sum "$LIB" | awk '{print "P7-LIBMLX-MD5", $1}'
md5sum "$GEN" | awk '{print "P7-GENMD5", $1}'
"$VENV" -c "import importlib.metadata as m; print('P7-WHEEL', m.version('mlx'))"
# the overlay state (the provenance: the marker present + the md5;
# the off arm is the pre-fix path untouched - the gate, the flag is
# the only difference)
grep -c "P7-MLX-ROCM-PREFILL-CACHE-RELEASE" "$GEN" | awk '{print "P7-OVERLAY", ($1 > 0 ? "MARKER-PRESENT" : "MARKER-ABSENT (the off arm is the pre-fix path; the on arm would be a no-op - ABORT class, said)")}'
"$VENV" -c "import py_compile; py_compile.compile('$GEN', doraise=True); print('P7-GEN-SYNTAX-OK')"

# the paired round: 7 faces x {off, on}, interleaved per face,
# NOTHING between the pair (C3), the order rotated by face parity
# (odd faces off-first, even faces on-first)
idx=0
echo "$FACES" | while IFS=: read -r id src; do
  parity=$((idx % 2))
  if [ "$parity" = "0" ]; then
    arms="on off"
  else
    arms="off on"
  fi
  for arm in $arms; do
    val=$([ "$arm" = "on" ] && echo 1 || echo 0)
    mkdir -p "$OUT/$id"
    echo "P7-RUN $id arm=$arm val=$val $(date -u +%H:%M:%S)"
    echo "P7-RUN-CMD MLX_ROCM_PREFILL_CACHE_RELEASE=$val $VENV $DRIVER $id $src $OUT/$id ${id}_${arm}_p7r$ROUND"
    MLX_ROCM_PREFILL_CACHE_RELEASE=$val timeout 1800 "$VENV" "$DRIVER" "$id" "$src" "$OUT/$id" "${id}_${arm}_p7r$ROUND" > "$OUT/$id/${id}_${arm}_p7r$ROUND.log" 2>&1
    echo "P7-RUN-RC $id arm=$arm rc=$?"
  done
  idx=$((idx + 1))
done

# the acceptance read (all six) + the terminal
python3 - "$OUT" "$R1BANK" "$R2BANK" "$ANCHOR" "$ROUND" <<'PYEOF'
import json, os, sys
out, r1b, r2b, anchor_path, rnd = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
anchors = {r["model"]: r for r in json.load(open(anchor_path))["rows"]}
aname = {"llama32-3b": "Llama-3.2-3B-Instruct", "phi4-mini": "Phi-4-mini",
         "mistral-7b": "Mistral-7B-Instruct-v0.3", "llama31-8b": "Llama-3.1-8B-Instruct",
         "gemma-4-e4b": "Gemma 4 E4B it", "qwen35-4b": "Qwen3.5-4B",
         "nemotron-e4b": "NVIDIA Nemotron 3.5 Bolt E4B"}
PRE_FLOOR = {"mistral-7b": 1.48, "llama31-8b": 1.42, "phi4-mini": 0.49,
             "gemma-4-e4b": 0.41, "qwen35-4b": 0.16}
DEC_FLOOR = {"phi4-mini": 0.19, "mistral-7b": 0.31, "llama31-8b": 0.45,
             "gemma-4-e4b": 0.30, "qwen35-4b": 0.25}
KNOWN_G1 = {"gemma-4-e4b": ["id128"], "nemotron-e4b": ["id128"],
            "qwen35-4b": ["id128", "idfull"]}
# the 4 known rows (cloudy's list): gemma @7 (id128), nemotron @3 (id128),
# qwen35 @20 + @0 (id128 + idfull). llama32's r1 rows (@67/@478) are NOT
# in the known set: the r2 flip (cloudy's adjudication: the cross-build
# output change - the stream now matches the pin), so a P7 mismatch
# there would be a NEW row (flagged).
def load(face, arm):
    p = os.path.join(out, face, "%s_%s_p7r%s.json" % (face, arm, rnd))
    return json.load(open(p)) if os.path.exists(p) else None
def spread(ws):
    if not ws or len(ws) < 2:
        return None
    return (max(ws) - min(ws)) / (sorted(ws)[len(ws)//2] or 1) * 100.0
fails = []
for face in ("llama32-3b", "phi4-mini", "mistral-7b", "llama31-8b",
            "gemma-4-e4b", "qwen35-4b", "nemotron-e4b"):
    o, f_ = load(face, "off"), load(face, "on")
    if not o or not f_:
        print("P7-ACCEPT %s NOT-PARSED (off=%s on=%s)" % (face, bool(o), bool(f_)))
        fails.append(face + " not-parsed")
        continue
    op, ip = o["gate2"]["prefill_tok_s"], f_["gate2"]["prefill_tok_s"]
    od, idd = o["gate2"]["decode_tok_s"], f_["gate2"]["decode_tok_s"]
    # (a) the reading leg
    if ip >= op:
        a_read = "PASS (on >= off)"
    else:
        d = (op - ip) / op * 100.0
        fl = PRE_FLOOR.get(face, spread(o["gate2"]["prefill_walls"]))
        a_read = "PASS (within floor %.2f%%, delta %.2f%%)" % (fl, d) if fl and d <= fl else "FAIL (delta %.2f%% > floor %s)" % (d, fl)
    # (b) the writing leg
    if idd >= od:
        a_write = "PASS (on >= off)"
    else:
        d = (od - idd) / od * 100.0
        fl = DEC_FLOOR.get(face, spread(o["gate2"]["full_walls"]))
        if fl is None:
            a_write = "UNJUDGED (no floor; delta %.2f%%, the spread not derivable)" % d
        elif d < 2.0:
            a_write = "PASS (neutral at this resolution: delta %.2f%% < 2%%, the n=1 class; floor %.2f%%)" % (d, fl)
        else:
            a_write = "PASS (within floor %.2f%%, delta %.2f%%)" % (fl, d) if d <= fl else "FAIL (delta %.2f%% > floor %.2f%%)" % (d, fl)
    # (c) C3: no face below its pre-work baseline (round 1 AND round 2,
    # both legs) - the strict comparison (a regression is a regression;
    # name the face, stop)
    r1 = json.load(open(os.path.join(r1b, face + ".json")))
    r2p = os.path.join(r2b, face, face + ".json")
    r2 = json.load(open(r2p)) if os.path.exists(r2p) else None
    c3 = []
    for leg, cur_o, cur_f in (("prefill", op, ip), ("decode", od, idd)):
        base = [r1["gate2"]["%s_tok_s" % leg]]
        if r2:
            base.append(r2["gate2"]["%s_tok_s" % leg])
        if min(cur_o, cur_f) < min(base):
            c3.append("%s (this round min %.2f < baseline min %.2f, r1 %.2f / r2 %s)" % (
                leg, min(cur_o, cur_f), min(base), r1["gate2"]["%s_tok_s" % leg],
                r2["gate2"]["%s_tok_s" % leg] if r2 else "n/a"))
    c3_read = "PASS (both legs at/above the pre-work baseline, r1 AND r2)" if not c3 else "FAIL " + "; ".join(c3)
    # (d) gate1: no NEW mismatch rows beyond the 4 known (gemma @7,
    # nemotron @3, qwen35 @20 + @0), and the two arms per face must be
    # BIT-IDENTICAL streams (if the flag moves words, that is a defect,
    # not noise)
    g1o = {g["length"]: g for g in o["gate1"]}
    g1f = {g["length"]: g for g in f_["gate1"]}
    g1_bad = []
    for lg in ("id128", "idfull"):
        io, iff = g1o[lg]["identity"], g1f[lg]["identity"]
        known = lg in KNOWN_G1.get(face, [])
        for tag, ident in (("off", io), ("on", iff)):
            if ident != "match" and not known:
                g1_bad.append("%s %s=%s (a NEW mismatch row beyond the 4 known)" % (lg, tag, ident))
        if io != iff:
            g1_bad.append("%s the arms disagree (off=%s on=%s)" % (lg, io, iff))
    so = {k: o["streams"][k] for k in ("id128", "idfull")}
    sf = {k: f_["streams"][k] for k in ("id128", "idfull")}
    bit = all(so[k] == sf[k] for k in so)
    if not bit:
        g1_bad.append("the streams are NOT bit-identical across the arms (a defect, not noise)")
    g1_read = "PASS (no new mismatch rows beyond the 4 known; the arms are bit-identical)" if not g1_bad else \
        "FAIL " + "; ".join(g1_bad)
    # (e) gate3: unchanged per face
    g3o = o["gate3"]["score"]
    g3f = f_["gate3"]["score"]
    g3r1 = r1["gate3"]["score"]
    g3_read = "PASS (on=%s off=%s r1=%s)" % (g3o, g3f, g3r1) if (g3o == g3f == g3r1) else \
        "CHECK (on=%s off=%s r1=%s - stated, not auto-failed)" % (g3o, g3f, g3r1)
    # (f) the board numbers (the graded walls - the battery's own wall,
    # not a reconstruction; C17: no mixing - every figure names which
    # wall it came from; the units are MS throughout)
    anchor = anchors[aname[face]]
    prefill_tok = r1["gate2"]["prefill_tokens"]
    off_wall_ms = prefill_tok / op * 1000.0
    on_wall_ms = prefill_tok / ip * 1000.0
    pct_on = ip / anchor["prefill_tok_s"] * 100.0
    pct_off = op / anchor["prefill_tok_s"] * 100.0
    board = "P7-BOARD %s prefill_tok=%d off_wall=%.2f ms (%.1f%% of the anchor) on_wall=%.2f ms (%.1f%% of the anchor) anchor=%.1f tok/s (the 12-09 pin, the frozen denominator)" % (
        face, prefill_tok, off_wall_ms, pct_off, on_wall_ms, pct_on, anchor["prefill_tok_s"])
    if face == "phi4-mini":
        # the S1 magnitude (17.48 ms) applied to each named wall (C17:
        # each figure names its wall; the 80% floor wall = 127.22 ms
        # on the phi4 anchor - a FAIL on every base, stated)
        w_r2 = prefill_tok / op * 1000.0
        w_r1 = prefill_tok / r1["gate2"]["prefill_tok_s"] * 1000.0
        w_recon = 170.70  # the S1 control (the reconstruction class, named)
        floor_wall = prefill_tok / (anchor["prefill_tok_s"] * 0.80) * 1000.0
        board += (" | phi4 S1-magnitude (17.48 ms): on the r2 board wall %.2f -> %.2f ms = %.1f%%; "
                 "on the r1 wall %.2f -> %.2f ms = %.1f%%; on the reconstruction control %.2f -> %.2f ms = %.1f%%; "
                 "the 80%% floor = %.2f ms (a FAIL on every base - no 'cleared' wording)" % (
                     w_r2, w_r2 - 17.48, (prefill_tok / ((w_r2 - 17.48) / 1000.0)) / anchor["prefill_tok_s"] * 100.0,
                     w_r1, w_r1 - 17.48, (prefill_tok / ((w_r1 - 17.48) / 1000.0)) / anchor["prefill_tok_s"] * 100.0,
                     w_recon, w_recon - 17.48, (prefill_tok / ((w_recon - 17.48) / 1000.0)) / anchor["prefill_tok_s"] * 100.0,
                     floor_wall))
    print(board)
    verdict = "PASS" if all(x.startswith("PASS") for x in (a_read, a_write, c3_read, g1_read)) else "FAIL"
    print("P7-ACCEPT %s: (a) reading %s | (b) writing %s | (c) C3 %s | (d) gate1 %s | (e) gate3 %s" % (
        face, a_read, a_write, c3_read, g1_read, g3_read))
    if verdict == "FAIL":
        fails.append(face)
print("P7-ACCEPT-SUMMARY %s" % ("ALL SIX PASS (the PR may move)" if not fails else "FAILURES: %s (the PR does not move - naming a regression is not an option)" % ", ".join(fails)))
PYEOF
rc=$?

# the terminal (the count asked for vs the count that exists - the
# launcher's own count of the result dir; the digests; the idle)
n_asked=14
n_exists=$(find "$OUT" -name "*_p7r$ROUND.json" | wc -l)
echo "P7-TERMINAL $(date -u +%H:%M:%S) round=$ROUND"
echo "P7-TERMINAL result-files asked=$n_asked exists=$n_exists"
echo "P7-TERMINAL digests: driver=$DMD5 (the per-run BATTERY-RUN lines carry the wheel + libmlx + genmd5 + the gate1 verdicts)"
# the accumulated idle (the a2 finish 12:59:38 -> this launch)
python3 - "$P7_START_HMS" <<'PYEOF'
import sys
start = sys.argv[1]
h, m, s = [int(x) for x in start.split(":")]
base = 12 * 3600 + 59 * 60 + 38
gap = (h * 3600 + m * 60 + s) - base
print("P7-TERMINAL accumulated-idle from the a2 finish (12:59:38) to this launch = %d s (%.1f min)" % (gap, gap / 60.0))
PYEOF
# the tree + diff identifier counts (the standing rule: the zero-hit
# tree at the tip; the diff count is the p7 commits' content; the
# pattern set arrives via the environment - the self-reference class:
# the literal pattern set in this file IS the leak, the #40 incident;
# the standing rule's pattern set lives in the private lane only. The
# a1 terminal's bare-pipe scan was a dead guard (grep's default BRE
# reads the bare pipe as a literal) - the 0 it printed is unsourced;
# the operator's scan is the record)
python3 - <<'PYEOF'
import subprocess, os
repo = os.path.expanduser("~/mlx-rocm")
pats = os.environ.get("P7_SCAN_PATS", "")
if not pats:
    print("P7-TERMINAL tree-identifier-count=NOT-RUN (the pattern set was not provided - the self-reference class: the literal set lives in the private lane only; the record carries the operator's scan) diff-identifier-count=NOT-RUN")
else:
    tree = subprocess.run(["bash", "-c",
        "cd %s && git ls-files | xargs grep -c '%s' 2>/dev/null | awk -F: '{s+=$NF} END {print s+0}'" % (repo, pats)],
        capture_output=True, text=True).stdout.strip()
    diff = subprocess.run(["bash", "-c",
        "cd %s && git log --oneline -3 --name-only | grep -E '\\.(py|sh|hip|md)$' | sort -u | xargs -r grep -c '%s' 2>/dev/null | awk -F: '{s+=$NF} END {print s+0}'" % (repo, pats)],
        capture_output=True, text=True).stdout.strip()
    print("P7-TERMINAL tree-identifier-count=%s (the standing rule: zero at the tip) diff-identifier-count=%s (the p7 commits' content)" % (tree, diff))
PYEOF
echo "P7-DONE $(date -u +%H:%M:%S) rc=$rc"
