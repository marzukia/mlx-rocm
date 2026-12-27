#!/bin/bash
# P5c SELF-CHECK (cloudy 12-18, the >3% rule, FIRST GPU ACTION after
# P3k): the unpatched-vs-patched prefill wall pair - same gguf, same
# prompt, same command (the -n 0 prefill-only form: the clean
# prefill wall, no decode kernels), back-to-back. The unpatched
# vehicle: build-rocm/bin/llama-cli (the P4 vehicle, f10ff3b
# unpatched). The patched vehicle: build-rocm-perf/bin/llama-cli
# (the p5c-perf branch at 416875b, the digest 0c11bd0e...,
# GGML_PERF UNSET = default OFF - no timing calls at all). THE RULE:
# if the instrument changes the measurement by more than 3%, the
# split is VOID and it is said immediately; no patched number ever
# goes into a comparison without this pair. Every command line
# stamped verbatim, both digests stamped. ONE OUTPUT DIRECTORY PER
# ATTEMPT (the clobber guard). nohup so a dropped ssh cannot stall
# it.
set -u
UNPATCHED=${UNPATCHED-$HOME/llama.cpp/build-rocm/bin/llama-cli}
PATCHED=${PATCHED-$HOME/llama.cpp/build-rocm-perf/bin/llama-cli}
M=${M-$HOME/.cache/huggingface/hub/models--unsloth--Phi-4-mini-instruct-GGUF/snapshots/78eb92a46fc37e6b524df991ed9aca9bc6aa7b80/Phi-4-mini-instruct.Q8_0.gguf}
PROMPT=${PROMPT-$HOME/mlx-rocm/harness/battery/identity_prompt.txt}
ATTEMPT=${ATTEMPT-1}
OUT=${OUT-/tmp/p5c_check_a$ATTEMPT}
[ -n "$UNPATCHED" ] || { echo "P5CC-ABORT UNPATCHED empty"; exit 1; }
[ -n "$PATCHED" ] || { echo "P5CC-ABORT PATCHED empty"; exit 1; }
[ -n "$M" ] || { echo "P5CC-ABORT M empty"; exit 1; }
[ -n "$PROMPT" ] || { echo "P5CC-ABORT PROMPT empty"; exit 1; }
[ -n "$OUT" ] || { echo "P5CC-ABORT OUT empty"; exit 1; }
if [ -d "$OUT" ] && [ "${FRESH:-0}" != "1" ]; then
    echo "P5CC-ABORT OUT exists (the clobber guard: one output dir per attempt - set FRESH=1 to reuse, or ATTEMPT=<n>)"
    exit 1
fi
cd "$HOME/mlx-rocm"
if [ "${DRY:-0}" = "1" ]; then
    echo "P5CC-DRY unpatched=$UNPATCHED"
    echo "P5CC-DRY patched=$PATCHED"
    echo "P5CC-DRY out=$OUT (attempt $ATTEMPT)"
    echo "P5CC-DRY resolved: <bin> -m $M -p <prompt> -n 0 --temp 0 -ngl 99 -t 8 -v > $OUT/p5cc_<bin>.out 2>&1"
    exit 0
fi
mkdir -p "$OUT"
echo "P5CC-START $(date -u +%H:%M:%S) attempt=$ATTEMPT"
md5sum "$M" | awk '{print "P5CC-GGUF-MD5", $1}'
sha256sum "$PROMPT" | cut -c1-16 | awk '{print "P5CC-PROMPT-SHA", $1}'
md5sum "$UNPATCHED" | awk '{print "P5CC-UNPATCHED-MD5", $1}'
md5sum "$PATCHED" | awk '{print "P5CC-PATCHED-MD5", $1}'
# run 1: the unpatched vehicle (the P4 vehicle, f10ff3b unpatched)
echo "P5CC-UNPATCHED-CMD $UNPATCHED -m $M -p $(cat "$PROMPT") -n 0 --temp 0 -ngl 99 -t 8 -v"
timeout 1500 "$UNPATCHED" -m "$M" -p "$(cat "$PROMPT")" -n 0 --temp 0 -ngl 99 -t 8 -v > "$OUT/p5cc_unpatched.out" 2>&1
echo "P5CC-UNPATCHED-RC rc=$?"
grep -E "prompt eval time" "$OUT/p5cc_unpatched.out" | head -2
# run 2: the patched vehicle (GGML_PERF unset = default OFF)
echo "P5CC-PATCHED-CMD $PATCHED -m $M -p $(cat "$PROMPT") -n 0 --temp 0 -ngl 99 -t 8 -v"
timeout 1500 "$PATCHED" -m "$M" -p "$(cat "$PROMPT")" -n 0 --temp 0 -ngl 99 -t 8 -v > "$OUT/p5cc_patched.out" 2>&1
echo "P5CC-PATCHED-RC rc=$?"
grep -E "prompt eval time" "$OUT/p5cc_patched.out" | head -2
# the >3% rule: the instrumented (default-OFF) binary vs the unpatched
python3 - "$OUT" <<'PYEOF'
import os, re, sys
out = sys.argv[1]
walls = {}
for tag in ("unpatched", "patched"):
    for ln in open(os.path.join(out, "p5cc_%s.out" % tag)):
        m = re.search(r"prompt eval time =\s+([0-9.]+) ms", ln)
        if m:
            walls[tag] = float(m.group(1))
if "unpatched" in walls and "patched" in walls:
    u, p = walls["unpatched"], walls["patched"]
    d = (p - u) / u * 100.0
    print("P5CC-PAIR unpatched_ms=%.2f patched_ms=%.2f delta=%+.1f%% within_3pct=%s" % (
        u, p, d, "YES" if abs(d) <= 3.0 else "NO - the split is VOID, said immediately"))
else:
    print("P5CC-PAIR walls missing: %s" % walls)
PYEOF
echo "P5CC-DONE $(date -u +%H:%M:%S)"
