#!/bin/bash
# P13.2 (cloudy P12 ruling, THE DECISIVE ONE): 4 runs, ~5 min of card.
# ONE BINARY (the capture wheel, the p13 venv) - the in-session paired
# control (the acceptance clause (d)): the base arm (the capture code
# inert) + the capture arm (the protocol armed), per rung (phi4-mini +
# llama31-8b). The prefill is outside the timed region (the W3
# decode class); the wall = the replay-step wall (the record step is
# 2x, not the measured class, stated); the per-step argmax sync is
# after the timed region (stated).
# GATES: the device-bound line per run; the arena overflow = the run
# does not count (stated); the bit-identical stream gate (the capture
# stream sha vs the base stream sha per rung - the pre-registered (c):
# the determinism FAIL is already live with 3 faces, so a change must
# not add rows); the wall printed before the read.
# PRE-REGISTERED (cloudy P12, written before any number exists):
# (a) capture removes >= 2 ms/token (>= 15% of the step) -> the
#     campaign's biggest single item, the main line;
# (b) capture removes < 1 ms -> the dispatch share is smaller than the
#     residual implies, the fusion half carries;
# (c) capture crashes or CHANGES OUTPUT -> a defect in our own unwired
#     path (banked), the fusion half carries.
# WHAT IS NOT ALLOWED: deciding from the code comment about the old
# rebuild-every-eval path being "a net loss" (a different mechanism).
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p132}
OUT=${OUT-$BASE/a$ATTEMPT}
PY=${PY-$HOME/.venvs/mlx-rocm-p13/bin/python}
PROBE=${PROBE-$HOME/llama.cpp/evidence/p13-1218/p132_captureprobe.py}
KVPROBE=${KVPROBE-$HOME/llama.cpp/evidence/p13-1218/p132_kvprobe.py}
PROMPT=${PROMPT-$HOME/mlx-rocm/harness/battery/identity_prompt.txt}
PHI4=${PHI4-models/Phi-4-mini-instruct-q8full}
LLAMA31=${LLAMA31-mlx-community/Llama-3.1-8B-Instruct-4bit}
N_STEPS=${N_STEPS-256}

if [ "${DRY:-0}" = "1" ]; then
    echo "P132-DRY py=$PY"
    echo "P132-DRY probe=$PROBE"
    echo "P132-DRY prompt=$PROMPT"
    echo "P132-DRY phi4=$PHI4"
    echo "P132-DRY llama31=$LLAMA31"
    echo "P132-DRY out=$OUT (attempt $ATTEMPT)"
    echo "P132-DRY n_steps=$N_STEPS"
    md5sum "$PROBE" 2>/dev/null | awk '{print "P132-DRY probe_md5", $1}'
    ls $HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/*.so 2>/dev/null | head -3 | xargs -r md5sum | awk '{print "P132-DRY wheel_so_md5", $1}'
    echo "P132-DRY r1: $PY $PROBE $PHI4 $PROMPT base $N_STEPS (the base arm, the capture code inert)"
    echo "P132-DRY r2: $PY $PROBE $PHI4 $PROMPT capture $N_STEPS (the capture arm, the protocol armed)"
    echo "P132-DRY r3: $PY $PROBE $LLAMA31 $PROMPT base $N_STEPS (the base arm, the capture code inert)"
    echo "P132-DRY r4: $PY $PROBE $LLAMA31 $PROMPT capture $N_STEPS (the capture arm, the protocol armed)"
    echo "P132-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi

[ -x "$PY" ] || { echo "P132-ABORT the p13 venv python is missing (the build did not land)"; exit 1; }
[ -f "$PROBE" ] || { echo "P132-ABORT the probe is missing"; exit 1; }
[ -f "$PROMPT" ] || { echo "P132-ABORT the prompt is missing"; exit 1; }
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "P132-ABORT $OUT exists and is non-empty (FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT"
cd "$HOME/mlx-rocm"
echo "P132-START $(date -u +%H:%M:%S) attempt=$ATTEMPT"
md5sum "$PROBE" | awk '{print "P132-PROBE-MD5", $1}'
ls $HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/*.so 2>/dev/null | head -3 | xargs -r md5sum | awk '{print "P132-WHEEL-SO-MD5 (the arm-own record - the p13 build log)", $1}'

wheelmd5() {
    ls $HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages/mlx/lib/*.so 2>/dev/null | head -3 | xargs -r md5sum | awk '{print $1}'
}

# the pre-flight control (cloudy P13.2 blocker ruling, the guard-vacuity
# family - effective now for every flag-gated arm): before the arm's
# clock starts, print in the arm's own log line: the venv path, the
# wheel version + the core .so md5, the import check result, and
# EVIDENCE THE FLAG EXISTS IN THE INSTALLED CODE (the installed .so's
# md5 + a strings line showing the flag symbol in the installed
# package, not the source tree). If the flag string is absent from the
# installed code, the arm is a NULL wearing a result and the run does
# not count.
precheck() {
    # $1 = tag
    local tag="$1"
    local SP=$HOME/.venvs/mlx-rocm-p13/lib/python3.14/site-packages
    echo "P132-PRECHECK-$tag venv=$HOME/.venvs/mlx-rocm-p13"
    local ver
    ver=$("$PY" -c "import importlib.metadata as m; print(m.version('mlx'))" 2>/dev/null)
    echo "P132-PRECHECK-$tag wheel_version=${ver:-NOT-INSTALLED}"
    echo "P132-PRECHECK-$tag so_md5=$(wheelmd5)"
    if "$PY" -c "import mlx.core" 2>/dev/null; then
        echo "P132-PRECHECK-$tag import_check=OK"
    else
        echo "P132-PRECHECK-$tag import_check=FAIL - the run does not count"
        return 1
    fi
    # the flag evidence: the decode-capture symbol in the installed .so
    # (the installed package, not the source tree)
    local sohit
    sohit=$(ls $SP/mlx/lib/*.so 2>/dev/null | head -3 | xargs -r strings 2>/dev/null | grep -c "decode_capture_begin")
    if [ "$sohit" -ge 1 ]; then
        echo "P132-PRECHECK-$tag flag_in_installed_code=PRESENT (the decode_capture_begin symbol in the installed .so, $sohit hits)"
    else
        echo "P132-PRECHECK-$tag flag_in_installed_code=ABSENT - the arm is a NULL wearing a result, the run does not count"
        return 1
    fi
    return 0
}

run() {
    # $1 = tag, $2 = model, $3 = mode
    local tag="$1" m="$2" mode="$3"
    local log="$OUT/${tag}_probe.log"
    echo "P132-RUN-CMD $tag: $PY $PROBE $m $PROMPT $mode $N_STEPS"
    echo "P132-WHEEL-MD5-$tag $(wheelmd5) (the arm-own record: the p13 wheel, the one binary - the env flag is the only difference between the arms, the pairing rule)"
    precheck "$tag" || { echo "P132-ABORT $tag: the pre-flight control failed - the run does not count"; return 1; }
    "$PY" "$PROBE" "$m" "$PROMPT" "$mode" "$N_STEPS" > "$log" 2>&1
    local rc=$?
    echo "P132-RUN-RC $tag rc=$rc"
    local bound
    bound=$(grep -c "bound HIP device" "$log")
    if [ "$bound" -ge 1 ]; then
        echo "P132-GATE1 $tag: the device-bound line present ($bound)"
    else
        echo "P132-GATE1-FAIL $tag: the device-bound line is MISSING - the run does not count (the CPU-run lesson)"
    fi
    grep -E "P132-DECODE-WALL|P132-ARENA|P132-STREAM-SHA|P132-FLOOR-FROZEN|P132-CAPTURE-|P132-PREFILL-DONE" "$log" | sed "s/^/P132-$tag /"
    return 0
}

run phi4_base "$PHI4" base
run phi4_cap "$PHI4" capture
run l31_base "$LLAMA31" base
run l31_cap "$LLAMA31" capture

# the kv-write class (the P13.1 ruling item 4: the missing class,
# 5 s of card, the real cache shape)
echo "P132-RUN-CMD kvwrite: $PY $KVPROBE"
precheck "kvwrite" || echo "P132-ABORT kvwrite: the pre-flight control failed - the run does not count"
"$PY" "$KVPROBE" > "$OUT/kvwrite_probe.log" 2>&1
echo "P132-RUN-RC kvwrite rc=$?"
bound=$(grep -c "bound HIP device" "$OUT/kvwrite_probe.log")
[ "$bound" -ge 1 ] && echo "P132-GATE1 kvwrite: the device-bound line present ($bound)" || echo "P132-GATE1-FAIL kvwrite: the device-bound line is MISSING - the run does not count"
grep -E "P132KV-" "$OUT/kvwrite_probe.log" | sed "s/^/P132-kvwrite /"

# the read: the walls side by side (BEFORE the pre-registered reads),
# the bit-identical stream gate per rung, the pre-registered reads
# applied by name
python3 - "$OUT" <<'PYEOF'
import os, re, sys
out = sys.argv[1]

def wall(tag):
    p = os.path.join(out, "%s_probe.log" % tag)
    if not os.path.exists(p):
        return None, None
    txt = open(p, errors="replace").read()
    m = re.search(r"P132-DECODE-WALL \S+: med=([\d.]+) ms/step", txt)
    s = re.search(r"P132-STREAM-SHA (\S+)", txt)
    return (float(m.group(1)) if m else None), (s.group(1) if s else None)

print("=" * 60)
print("P132-DECODE-STEP (one binary, the in-session paired control; the prefill outside the timed region; the record step 2x, not the measured class, stated; the per-step argmax sync after the timed region, stated)")
# the regression check (the P13.2 gate: the new wheel with the flag OFF
# vs the banked base numbers, LABELLED CROSS-SESSION - if flag-off is
# materially different from the banked base, the wiring itself costs
# something: a finding, not noise)
BANKED = {"phi4-mini": (13.74, 13.73, "the W3 battery decode (72.75/72.82 tok/s, the error-bar run)"),
          "llama31-8b": (14.44, 14.39, "the battery decode (69.25/69.49 tok/s, the error-bar run)")}
for rung, bt in (("phi4-mini", "phi4_base"), ("llama31-8b", "l31_base")):
    bw, _ = wall(bt)
    lo, hi, src = BANKED[rung]
    if bw:
        if min(lo, hi) - 0.05 * min(lo, hi) <= bw <= max(lo, hi) + 0.05 * max(lo, hi):
            print("P132-REGRESSION %s: the p13 wheel flag-off %.4f ms/step is inside the banked base %.2f-%.2f ms/step (%s) - the wiring is neutral (the cross-session comparison, labelled)" % (rung, bw, lo, hi, src))
        else:
            print("P132-REGRESSION %s: the p13 wheel flag-off %.4f ms/step is OUTSIDE the banked base %.2f-%.2f ms/step (%s) - the wiring itself costs something: a finding, not noise (the cross-session comparison, labelled)" % (rung, bw, lo, hi, src))
    else:
        print("P132-REGRESSION %s: NOT-COMPUTED (the base wall is missing)" % rung)
for rung, bt, ct in (("phi4-mini", "phi4_base", "phi4_cap"), ("llama31-8b", "l31_base", "l31_cap")):
    bw, bs = wall(bt)
    cw, cs = wall(ct)
    print("P132-WALL-PAIR %s: base=%.4f ms/step (%.2f tok/s) capture=%.4f ms/step (%.2f tok/s) removed=%+.4f ms/token (%+.2f%% of the base step)" % (
        rung, bw or -1, 1000 / bw if bw else 0, cw or -1, 1000 / cw if cw else 0,
        (cw - bw) if (bw and cw) else -1, ((cw - bw) / bw * 100.0) if (bw and cw) else 0.0))
    # the bit-identical stream gate (the pre-registered (c))
    if bs and cs:
        if bs == cs:
            print("P132-STREAM-GATE %s: BIT-IDENTICAL (the capture stream sha == the base stream sha)" % rung)
        else:
            print("P132-STREAM-GATE %s: CHANGED (the capture stream sha %s != the base stream sha %s - the pre-registered (c): a defect in our own unwired path, not a result)" % (rung, cs, bs))
    else:
        print("P132-STREAM-GATE %s: NOT-COMPUTED (a stream sha is missing - the run does not count)" % rung)
    # the pre-registered reads, applied by name (the stream gate (c)
    # takes precedence: a changed stream = a defect, regardless of the
    # wall)
    if cs and bs and cs != bs:
        print("P132-PRE-REGISTERED %s: (c) APPLIES (the output CHANGED - a defect in our own unwired path, not a result; bank the defect, the fusion half carries)" % rung)
    elif bw and cw:
        removed = bw - cw
        if removed >= 2.0:
            print("P132-PRE-REGISTERED %s: (a) APPLIES (capture removes %.2f ms/token >= 2 ms, >= 15%% of the step - the campaign's biggest single item, the main line)" % (rung, removed))
        elif removed < 1.0:
            print("P132-PRE-REGISTERED %s: (b) APPLIES (capture removes %.2f ms/token < 1 ms - the dispatch share is smaller than the residual implies, the fusion half carries)" % (rung, removed))
        else:
            print("P132-PRE-REGISTERED %s: (a)/(b) do not apply (capture removes %.2f ms/token - in the 1-2 ms band; the data is reported, no verdict)" % (rung, removed))
    else:
        print("P132-PRE-REGISTERED %s: NOT-COMPUTED (a wall is missing - the run does not count)" % rung)
print("=" * 60)
PYEOF
rc=$?
echo "P132-READ-RC rc=$rc"
echo "P132-DONE $(date -u +%H:%M:%S) rc=$rc"
echo "P132-RESULT-FILES $(find "$OUT" -type f | wc -l)"
