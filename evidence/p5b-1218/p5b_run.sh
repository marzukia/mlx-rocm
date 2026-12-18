#!/bin/bash
# P5b (cloudy 12-18, the anchor-form question, AMENDED: 5 reference
# runs instead of 3, because the cold/warm story and the -n story
# make different predictions and only the ORDER can separate them:
# (a) P4 form, (b) P5 prefill-only form, (c) P5 form again, (d) P4
# form again, (e) the anchor's recorded class from the pins (cli,
# -ngl 99, -t 8, -n 512, --temp 0; the pin: harness/pins/
# llama-anchors-9070xt-1209.json, "ROCm RX 9070 XT (same card as
# our arm), -ngl 99, f10ff3b tree build-rocm", gen=512, threads=8,
# prompt_sha d28eebde...). Same process fresh per run, every command
# line stamped verbatim in the log, same build/gguf/prompt. THE
# PRE-REGISTERED READ (no discretion): the form effect is real only
# if a-b and d-c BOTH point the same way; if instead (a) and (d)
# differ from each other by more than their own run-to-run spread
# while the form is constant, the gap is moment-in-session and it is
# said plainly - it is not a mechanism, it is drift, and drift gets
# a control, not a story. THE +/-5% ANCHOR-FORM TEST still runs on
# top: whichever configuration lands within 5% of 101.778 ms carries
# its command line as the denominator's provenance, and if none does
# the anchor question goes to the operator with all the numbers (the
# anchor value is untouched either way - the standing order forbids
# it without the operator's word). ONE OUTPUT DIRECTORY PER ATTEMPT
# (the clobber finding: /tmp/p5b_a1, /tmp/p5b_a2, ...; the FRESH/
# ATTEMPT guard). DRY=1 prints the resolved command lines + the
# digests (the C15 pre-flight, side-effect-free), no GPU. The GPU run
# queues behind P3h (the one-holder discipline). nohup so a dropped
# ssh cannot stall it.
set -u
LLAMA=${LLAMA-$HOME/llama.cpp/build-rocm/bin/llama-cli}
M=${M-$HOME/.cache/huggingface/hub/models--unsloth--Phi-4-mini-instruct-GGUF/snapshots/78eb92a46fc37e6b524df991ed9aca9bc6aa7b80/Phi-4-mini-instruct.Q8_0.gguf}
PROMPT=${PROMPT-$HOME/mlx-rocm/harness/battery/identity_prompt.txt}
ATTEMPT=${ATTEMPT-1}
OUT=${OUT-/tmp/p5b_a$ATTEMPT}
[ -n "$LLAMA" ] || { echo "P5B-ABORT LLAMA empty"; exit 1; }
[ -n "$M" ] || { echo "P5B-ABORT M empty"; exit 1; }
[ -n "$PROMPT" ] || { echo "P5B-ABORT PROMPT empty"; exit 1; }
[ -n "$OUT" ] || { echo "P5B-ABORT OUT empty"; exit 1; }
if [ -d "$OUT" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "P5B-ABORT OUT exists (the clobber guard: one output dir per attempt - set FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
cd "$HOME/mlx-rocm"
if [ "${DRY:-0}" = "1" ]; then
    echo "P5B-DRY llama=$LLAMA"
    echo "P5B-DRY out=$OUT (attempt $ATTEMPT)"
    echo "P5B-DRY resolved-a: $LLAMA -m $M -p <prompt> -n 512 --temp 0 -ngl 99 -t 8 -v > $OUT/p5b_a.out 2>&1"
    echo "P5B-DRY resolved-b: $LLAMA -m $M -p <prompt> -n 0 --temp 0 -ngl 99 -t 8 -v > $OUT/p5b_b.out 2>&1"
    echo "P5B-DRY resolved-c: $LLAMA -m $M -p <prompt> -n 0 --temp 0 -ngl 99 -t 8 -v > $OUT/p5b_c.out 2>&1"
    echo "P5B-DRY resolved-d: $LLAMA -m $M -p <prompt> -n 512 --temp 0 -ngl 99 -t 8 -v > $OUT/p5b_d.out 2>&1"
    echo "P5B-DRY resolved-e: $LLAMA -m $M -p <prompt> -n 512 --temp 0 -ngl 99 -t 8 -v > $OUT/p5b_e.out 2>&1"
    exit 0
fi
mkdir -p "$OUT"
echo "P5B-START $(date -u +%H:%M:%S) attempt=$ATTEMPT"
echo "P5B-BUILD $(cd "$HOME/llama.cpp" && git rev-parse --short HEAD)"
md5sum "$M" | awk '{print "P5B-GGUF-MD5", $1}'
sha256sum "$PROMPT" | cut -c1-16 | awk '{print "P5B-PROMPT-SHA", $1}'
md5sum "$LLAMA" | awk '{print "P5B-LLAMA-MD5", $1}'
# run (a): the P4 form (generation on)
echo "P5B-A-CMD $LLAMA -m $M -p $(cat "$PROMPT") -n 512 --temp 0 -ngl 99 -t 8 -v"
timeout 1500 "$LLAMA" -m "$M" -p "$(cat "$PROMPT")" -n 512 --temp 0 -ngl 99 -t 8 -v > "$OUT/p5b_a.out" 2>&1
echo "P5B-A-RC rc=$?"
grep -E "prompt eval time|eval time" "$OUT/p5b_a.out" | head -3
# run (b): the P5 prefill-only form
echo "P5B-B-CMD $LLAMA -m $M -p $(cat "$PROMPT") -n 0 --temp 0 -ngl 99 -t 8 -v"
timeout 1500 "$LLAMA" -m "$M" -p "$(cat "$PROMPT")" -n 0 --temp 0 -ngl 99 -t 8 -v > "$OUT/p5b_b.out" 2>&1
echo "P5B-B-RC rc=$?"
grep -E "prompt eval time|eval time" "$OUT/p5b_b.out" | head -3
# run (c): the P5 form again (the order control for the form effect)
echo "P5B-C-CMD $LLAMA -m $M -p $(cat "$PROMPT") -n 0 --temp 0 -ngl 99 -t 8 -v"
timeout 1500 "$LLAMA" -m "$M" -p "$(cat "$PROMPT")" -n 0 --temp 0 -ngl 99 -t 8 -v > "$OUT/p5b_c.out" 2>&1
echo "P5B-C-RC rc=$?"
grep -E "prompt eval time|eval time" "$OUT/p5b_c.out" | head -3
# run (d): the P4 form again (the order control for the form effect)
echo "P5B-D-CMD $LLAMA -m $M -p $(cat "$PROMPT") -n 512 --temp 0 -ngl 99 -t 8 -v"
timeout 1500 "$LLAMA" -m "$M" -p "$(cat "$PROMPT")" -n 512 --temp 0 -ngl 99 -t 8 -v > "$OUT/p5b_d.out" 2>&1
echo "P5B-D-RC rc=$?"
grep -E "prompt eval time|eval time" "$OUT/p5b_d.out" | head -3
# run (e): the anchor's recorded class (cli, -ngl 99, -t 8, -n 512,
# --temp 0; the pin's cited form)
echo "P5B-E-CMD $LLAMA -m $M -p $(cat "$PROMPT") -n 512 --temp 0 -ngl 99 -t 8 -v"
timeout 1500 "$LLAMA" -m "$M" -p "$(cat "$PROMPT")" -n 512 --temp 0 -ngl 99 -t 8 -v > "$OUT/p5b_e.out" 2>&1
echo "P5B-E-RC rc=$?"
grep -E "prompt eval time|eval time" "$OUT/p5b_e.out" | head -3
# the pre-registered read (the amended form-effect test + the +/-5%
# anchor-form test on top)
python3 - "$OUT" <<'PYEOF'
import os, re, sys
out = sys.argv[1]
anchor = 101.778
walls = {}
for tag in ("a", "b", "c", "d", "e"):
    wall = None
    try:
        for ln in open(os.path.join(out, "p5b_%s.out" % tag)):
            m = re.search(r"prompt eval time =\s+([0-9.]+) ms", ln)
            if m:
                wall = float(m.group(1))
    except Exception:
        pass
    walls[tag] = wall
    if wall:
        d = (wall - anchor) / anchor * 100.0
        print("P5B-READ %s prompt_eval_ms=%.2f delta_vs_anchor=%+.1f%% within_5pct=%s" % (
            tag, wall, d, "YES" if abs(d) <= 5.0 else "no"))
    else:
        print("P5B-READ %s prompt_eval=NOT-PRINTED" % tag)
# the form effect: a-b and d-c must both point the same way
pairs = (("a", "b"), ("d", "c"))
for x, y in pairs:
    if walls.get(x) and walls.get(y):
        print("P5B-FORM %s-%s delta_ms=%.2f" % (x, y, walls[x] - walls[y]))
if walls.get("a") and walls.get("d"):
    print("P5B-RUNTO-RUN a-d delta_ms=%.2f" % (walls["a"] - walls["d"]))
PYEOF
echo "P5B-DONE $(date -u +%H:%M:%S)"
