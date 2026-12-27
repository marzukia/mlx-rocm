#!/bin/bash
# P8 (cloudy 12-18 P8 order, the next real gap - the decode leg is where
# all seven faces fail and it is needed under either answer to the leg
# question): the per-op split on the REFERENCE, phi4-mini (the same gguf
# 638ab78d, the same prompt sha d28eebde), TWO forms: (a) prefill-only,
# (b) prefill + 256 decode. 4 runs: each form on the patched build AND
# the unpatched vehicle (the level pair, so the instrument cost is inside
# every number). The instrument is valid (the S2 pair on 70ac00b1: the
# patched vehicle -2.5%, inside the 3% gate, the offload line 3/3).
# THE UNPATCHED VEHICLE: build-rocm/bin/llama-cli (f10ff3b, the 12-09
# anchor vehicle class, digest ed1c14f3). THE PATCHED VEHICLE:
# build-rocm-perf/bin/llama-cli (the p5c-perf branch, the 70ac00b1
# rebuild, digest 70ac00b1...; GGML_PERF=1 = the per-op wall at the
# per-op dispatch + the end-of-graph sync tail, the [ggml-perf] lines
# the per-op split, the [ggml-perf-graph] line the running total + the
# sync tail).
# GATES: the offload line required in every run or the run does not
# count (the CPU-build lesson); coverage >= 85% with the remainder
# ALWAYS printed; the patched-vs-unpatched wall pair shown BEFORE any
# per-op number is quoted; one directory per attempt (the clobber rule);
# DRY first with the RESOLVED command lines printed; the session
# START/DONE stamps (both were missing on P3m).
# OUTPUT: a per-op table per form (the op classes, ms and %), the
# reference's prefill and decode rates from the same runs, and the
# instrument's own cost stated next to every figure. Bank:
# reports/p8-1218 + evidence, the manifest find-based, the identifier
# count printed alongside.
#
# Runs, back to back, one fresh process each (the P5c form - the
# llama-cli single-task mode, the model loaded once per run, no prior
# request in the process):
#   1 form-a-unpatched  -n 0     (the clean prefill wall, the class the
#                                 S2 pair validated)
#   2 form-a-patched    -n 0     GGML_PERF=1 (the prefill per-op table)
#   3 form-b-unpatched  -n 256   (prefill + 256 decode, no instrument)
#   4 form-b-patched    -n 256   GGML_PERF=1 (the prefill + decode
#                                 per-op table)
set -u
ATTEMPT=${ATTEMPT-1}
BASE=${BASE-/tmp/p8}
OUT=${OUT-$BASE/a$ATTEMPT}
UNPATCHED=${UNPATCHED-$HOME/llama.cpp/build-rocm/bin/llama-cli}
PATCHED=${PATCHED-$HOME/llama.cpp/build-rocm-perf/bin/llama-cli}
M=${M-$HOME/.cache/huggingface/hub/models--unsloth--Phi-4-mini-instruct-GGUF/snapshots/78eb92a46fc37e6b524df991ed9aca9bc6aa7b80/Phi-4-mini-instruct.Q8_0.gguf}
PROMPT=${PROMPT-$HOME/mlx-rocm/harness/battery/identity_prompt.txt}
# DRY=1: the resolved command lines + the digests (side-effect-free).
if [ "${DRY:-0}" = "1" ]; then
    echo "P8-DRY unpatched=$UNPATCHED"
    echo "P8-DRY patched=$PATCHED"
    echo "P8-DRY model=$M"
    echo "P8-DRY prompt=$PROMPT"
    echo "P8-DRY out=$OUT (attempt $ATTEMPT)"
    md5sum "$M" 2>/dev/null | awk '{print "P8-DRY gguf_md5", $1}'
    sha256sum "$PROMPT" 2>/dev/null | cut -c1-16 | awk '{print "P8-DRY prompt_sha", $1}'
    md5sum "$UNPATCHED" 2>/dev/null | awk '{print "P8-DRY unpatched_md5", $1}'
    md5sum "$PATCHED" 2>/dev/null | awk '{print "P8-DRY patched_md5", $1}'
    echo "P8-DRY 1: $UNPATCHED -m $M -p <prompt> -n 0 --temp 0 -ngl 99 -t 8 -v"
    echo "P8-DRY 2: GGML_PERF=1 $PATCHED -m $M -p <prompt> -n 0 --temp 0 -ngl 99 -t 8 -v"
    echo "P8-DRY 3: $UNPATCHED -m $M -p <prompt> -n 256 --temp 0 -ngl 99 -t 8 -v"
    echo "P8-DRY 4: GGML_PERF=1 $PATCHED -m $M -p <prompt> -n 256 --temp 0 -ngl 99 -t 8 -v"
    echo "P8-DRY-DONE $(date -u +%H:%M:%S)"
    exit 0
fi

[ -n "$UNPATCHED" ] || { echo "P8-ABORT UNPATCHED empty"; exit 1; }
[ -n "$PATCHED" ] || { echo "P8-ABORT PATCHED empty"; exit 1; }
[ -f "$M" ] || { echo "P8-ABORT model missing"; exit 1; }
[ -f "$PROMPT" ] || { echo "P8-ABORT prompt missing"; exit 1; }
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "P8-ABORT $OUT exists and is non-empty (the clobber rule: one output dir per attempt - FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
mkdir -p "$OUT"
cd "$HOME/mlx-rocm"
echo "P8-START $(date -u +%H:%M:%S) attempt=$ATTEMPT"
md5sum "$M" | awk '{print "P8-GGUF-MD5", $1}'
sha256sum "$PROMPT" | cut -c1-16 | awk '{print "P8-PROMPT-SHA", $1}'
md5sum "$UNPATCHED" | awk '{print "P8-UNPATCHED-MD5", $1}'
md5sum "$PATCHED" | awk '{print "P8-PATCHED-MD5", $1}'

# the session-level P7 finish (the accumulated-idle baseline: 13:34:52,
# the P7 r1_a1 DONE stamp)
P7FIN="13:34:52"

run_one() {
    # $1 = tag, $2 = bin, $3 = n, $4 = perf (0/1)
    local tag="$1" bin="$2" n="$3" perf="$4"
    local out="$OUT/${tag}.out"
    local cmd="$bin -m $M -p <prompt-file> -n $n --temp 0 -ngl 99 -t 8 -v"
    if [ "$perf" = "1" ]; then
        echo "P8-RUN-CMD $tag: GGML_PERF=1 $cmd"
        GGML_PERF=1 timeout 1500 "$bin" -m "$M" -p "$(cat "$PROMPT")" -n "$n" --temp 0 -ngl 99 -t 8 -v > "$out" 2>&1
    else
        echo "P8-RUN-CMD $tag: $cmd"
        timeout 1500 "$bin" -m "$M" -p "$(cat "$PROMPT")" -n "$n" --temp 0 -ngl 99 -t 8 -v > "$out" 2>&1
    fi
    local rc=$?
    echo "P8-RUN-RC $tag rc=$rc"
    # GATE 1: the offload line required in every run or the run does
    # not count (the CPU-build lesson: the 70x gap was a build, not an
    # instrument)
    local off
    off=$(grep -c "offloaded 33/33 layers to GPU" "$out")
    if [ "$off" -ge 1 ]; then
        echo "P8-GATE1 $tag: offload line present (3/3 class: $off)"
    else
        echo "P8-GATE1-FAIL $tag: the offload line is MISSING - the run does not count (the CPU-build lesson)"
    fi
}

run_one form-a-unpatched "$UNPATCHED" 0 0
run_one form-a-patched "$PATCHED" 0 1
run_one form-b-unpatched "$UNPATCHED" 256 0
run_one form-b-patched "$PATCHED" 256 1

# the read: the wall pair BEFORE any per-op number (the level pair -
# the instrument cost is inside every number), the per-op tables, the
# coverage guard (>= 85%, the remainder always printed), the rates
python3 - "$OUT" <<'PYEOF'
import os, re, sys
out = sys.argv[1]

def parse(tag, with_perf):
    p = os.path.join(out, "%s.out" % tag)
    d = {"tag": tag, "ok": True}
    if not os.path.exists(p):
        d["ok"] = False
        return d
    txt = open(p, errors="replace").read()
    m = re.search(r"prompt eval time =\s+([0-9.]+) ms /\s+([0-9]+) tokens", txt)
    d["prompt_ms"] = float(m.group(1)) if m else None
    d["prompt_tok"] = int(m.group(2)) if m else None
    m = re.search(r"generation time =\s+([0-9.]+) ms /\s+([0-9]+) tokens", txt)
    if m is None:
        # the vehicle's actual line (the slot print_timing class, the
        # p5cc a1 outputs): "eval time = X ms / N tokens" (the
        # "prompt eval time" line is the prefill; the bare "eval
        # time" is the decode - the lookbehind keeps them apart)
        m = re.search(r"(?<!prompt )eval time =\s+([0-9.]+) ms /\s+([0-9]+) tokens", txt)
    d["gen_ms"] = float(m.group(1)) if m else None
    d["gen_tok"] = int(m.group(2)) if m else None
    d["offload"] = "offloaded 33/33 layers to GPU" in txt
    if with_perf:
        ops = {}
        for line in txt.splitlines():
            m = re.match(r"\[ggml-perf\] (\S+) ([0-9.]+)\s*$", line)
            if m:
                k = m.group(1)
                ops[k] = ops.get(k, [0.0, 0])
                ops[k][0] += float(m.group(2))
                ops[k][1] += 1
        d["ops"] = ops
        d["n_op_lines"] = sum(v[1] for v in ops.values())
        # the process-wide totals (the last [ggml-perf-graph] line)
        g = None
        for line in txt.splitlines():
            m = re.search(r"\[ggml-perf-graph\] sum_ms=([0-9.]+) ops=(\d+) sync_tail_ms=([0-9.]+)", line)
            if m:
                g = (float(m.group(1)), int(m.group(2)), float(m.group(3)))
        d["sum_ms"], d["n_ops"], d["tail_ms"] = (g if g else (None, None, None))
    return d

def wall(d, form):
    if d.get("prompt_ms") is None:
        return None
    if form == "a":
        return d["prompt_ms"]
    return d["prompt_ms"] + (d.get("gen_ms") or 0.0)

res = {}
for tag in ("form-a-unpatched", "form-a-patched", "form-b-unpatched", "form-b-patched"):
    res[tag] = parse(tag, "patched" in tag)

for form in ("a", "b"):
    u = res["form-%s-unpatched" % form]
    p = res["form-%s-patched" % form]
    print("=" * 60)
    print("P8-FORM-%s (prefill%s)" % (form.upper(), "+256-decode" if form == "b" else "-only"))
    # the wall pair FIRST (the level pair; the instrument cost is
    # stated next to every figure)
    wu, wp = wall(u, form), wall(p, form)
    if wu and wp:
        cost = wp - wu
        print("P8-WALL-PAIR form-%s: unpatched=%.2f ms patched=%.2f ms instrument_cost=%+.2f ms (%+.2f%%)" % (
            form, wu, wp, cost, cost / wu * 100.0))
    else:
        print("P8-WALL-PAIR form-%s: MISSING (unpatched=%s patched=%s) - the run does not count" % (
            form, wu, wp))
    # the offload gate
    for d in (u, p):
        if d.get("ok") and not d.get("offload"):
            print("P8-GATE1-FAIL %s: the offload line is missing - the run does not count (the CPU-build lesson)" % d["tag"])
    # the rates (from the same runs)
    if u.get("prompt_ms"):
        print("P8-RATES form-%s (unpatched): prefill %.2f tok/s (%.2f ms / %d tok)" % (
            form, u["prompt_tok"] / (u["prompt_ms"] / 1000.0), u["prompt_ms"], u["prompt_tok"]))
    if u.get("gen_ms"):
        print("P8-RATES form-%s (unpatched): decode %.2f tok/s (%.2f ms / %d tok)" % (
            form, u["gen_tok"] / (u["gen_ms"] / 1000.0), u["gen_ms"], u["gen_tok"]))
    if p.get("prompt_ms"):
        print("P8-RATES form-%s (patched): prefill %.2f tok/s (%.2f ms / %d tok)" % (
            form, p["prompt_tok"] / (p["prompt_ms"] / 1000.0), p["prompt_ms"], p["prompt_tok"]))
    if p.get("gen_ms"):
        print("P8-RATES form-%s (patched): decode %.2f tok/s (%.2f ms / %d tok)" % (
            form, p["gen_tok"] / (p["gen_ms"] / 1000.0), p["gen_ms"], p["gen_tok"]))
    # the per-op table (the patched run only - the unpatched build has
    # no per-op profiler, stated)
    if p.get("ok") and p.get("ops"):
        w = wp or 0.0
        tot = sum(v[0] for v in p["ops"].values())
        tail = p.get("tail_ms") or 0.0
        cov = (tot + tail) / w * 100.0 if w else None
        rem = w - (tot + tail) if w else None
        print("P8-PEROP form-%s (n_op_lines=%d, sum_ms=%.2f, sync_tail_ms=%.2f):" % (
            form, p.get("n_op_lines", 0), tot, tail))
        for k, (ms, cnt) in sorted(p["ops"].items(), key=lambda kv: -kv[1][0]):
            print("  %-14s %10.2f ms  %6.2f%% of op-sum  %6.2f%% of wall  n=%d" % (
                k, ms, ms / tot * 100.0 if tot else 0.0,
                ms / w * 100.0 if w else 0.0, cnt))
        # the coverage guard (>= 85%, the remainder always printed)
        if cov is not None:
            verdict = "VALID" if cov >= 85.0 else "VOID (coverage < 85%)"
            print("P8-COVERAGE form-%s: %.1f%% (%s) - remainder %.2f ms (always printed)" % (
                form, cov, verdict, rem))
        else:
            print("P8-COVERAGE form-%s: NOT-COMPUTED (no wall)" )
    else:
        print("P8-PEROP form-%s: NOT-PRINTED (the patched run is missing or has no [ggml-perf] lines - the run does not count)" % form)
print("=" * 60)
PYEOF
rc=$?
echo "P8-READ-RC rc=$rc"

# the accumulated idle (the P7 finish 2026-12-18 13:34:52 UTC -> this
# launch; the P7 stamps are date -u, the box clock is UTC - stated)
python3 - <<'PYEOF'
from datetime import datetime, timezone
launch = datetime.now(timezone.utc)
base = datetime(2026, 12, 18, 13, 34, 52, tzinfo=timezone.utc)
gap = int((launch - base).total_seconds())
print("P8-TERMINAL accumulated-idle from the P7 finish (13:34:52 UTC) to this launch = %d s (%.1f min)" % (gap, gap / 60.0))
PYEOF

# the tree + diff identifier counts (the pattern set arrives via the
# environment - the self-reference class: the literal set in this file
# IS the leak, the #40 incident; the standing rule's pattern set lives
# in the private lane only)
python3 - <<'PYEOF'
import subprocess, os
repo = os.path.expanduser("~/mlx-rocm")
pats = os.environ.get("P8_SCAN_PATS", "")
if not pats:
    print("P8-TERMINAL tree-identifier-count=NOT-RUN (the pattern set was not provided - the self-reference class: the literal set lives in the private lane only; the record carries the operator's scan) diff-identifier-count=NOT-RUN")
else:
    tree = subprocess.run(["bash", "-c",
        "cd %s && git ls-files | xargs grep -cE '%s' 2>/dev/null | awk -F: '{s+=$NF} END {print s+0}'" % (repo, pats)],
        capture_output=True, text=True).stdout.strip()
    diff = subprocess.run(["bash", "-c",
        "cd %s && git log --oneline -3 --name-only | grep -E '\\.(py|sh|hip|md)$' | sort -u | xargs -r grep -cE '%s' 2>/dev/null | awk -F: '{s+=$NF} END {print s+0}'" % (repo, pats)],
        capture_output=True, text=True).stdout.strip()
    print("P8-TERMINAL tree-identifier-count=%s (the standing rule: zero at the tip) diff-identifier-count=%s (the p8 commits' content)" % (tree, diff))
PYEOF
echo "P8-DONE $(date -u +%H:%M:%S) rc=$rc"
echo "P8-RESULT-FILES $(find "$OUT" -type f | wc -l) (expected 4: one per run)"