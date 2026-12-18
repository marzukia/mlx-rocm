#!/bin/bash
# P5 (cloudy-approved 12-18, the reference-side bucket split, the honest
# route as proposed - not a substituted denominator): the f10ff3b
# reference vehicle's per-op prefill split, same gguf, same prompt,
# one run. EVIDENCE BEFORE BUILD (on the record, the GATE-CHANGELOG P3f
# pre-run entry): the f10ff3b tree carries NO op-level profiling build
# flag (the GGML_PERF class is absent: grep across ggml/src + src +
# include = 0 hits, the full ggml CMake option list checked - no such
# option; llama_perf_context carries totals only, the P4 record
# stated). THE HONEST OP-LEVEL ROUTE ON THIS VEHICLE (cloudy-approved
# 12-18): rocprof (the kernel trace, /opt/rocm/bin, present on the
# box) on the P4 command with -n 0 (the clean prefill-only
# attribution: the prompt-eval window is the whole run, no decode
# kernels to subtract; the same vehicle, the same gguf, the same
# prompt, the same flags otherwise - the P4 command verbatim with -n
# 512 -> -n 0). THE GUARD (cloudy's fix 12-18, because the original
# guard could never pass: kernel-time sums are always BELOW the wall
# - the launch gaps - so "must account for the prompt-eval total"
# would void every result): report the kernel sum, the stated wall
# total, and the coverage ratio; the split is VALID if coverage >=
# 85%, and the unaccounted remainder is always printed. THE BINARY
# DIGEST is stamped (the P4 vehicle: build f10ff3b, the build-rocm
# binary, the llamacli md5 in the log - the comparison is
# attributable). FALLBACK (if -n 0 does not print the prompt-eval
# total): the P4-identical -n 512 under rocprof, the prefill window
# attributed by the trace timestamps (stated). The GPU run queues
# behind P3g (the one-holder discipline). One run, phi4, ~1-3 min,
# nohup so a dropped ssh cannot stall it.
set -u
VENV=${VENV-$HOME/.venvs/mlx-rocm-c2b/bin/python}
LLAMA=${LLAMA-$HOME/llama.cpp/build-rocm/bin/llama-cli}
M=${M-$HOME/.cache/huggingface/hub/models--unsloth--Phi-4-mini-instruct-GGUF/snapshots/78eb92a46fc37e6b524df991ed9aca9bc6aa7b80/Phi-4-mini-instruct.Q8_0.gguf}
PROMPT=${PROMPT-$HOME/mlx-rocm/harness/battery/identity_prompt.txt}
PROF=${PROF-/opt/rocm/bin/rocprof}
PROFARGS=${PROFARGS---hip-trace}
OUT=${OUT-/tmp/p5}
N=${N-0}
[ -n "$LLAMA" ] || { echo "P5-ABORT LLAMA empty"; exit 1; }
[ -n "$M" ] || { echo "P5-ABORT M empty"; exit 1; }
[ -n "$PROMPT" ] || { echo "P5-ABORT PROMPT empty"; exit 1; }
[ -n "$OUT" ] || { echo "P5-ABORT OUT empty"; exit 1; }
mkdir -p "$OUT"
cd "$HOME/mlx-rocm"
if [ "${DRY:-0}" = "1" ]; then
    echo "P5-DRY llama=$LLAMA"
    echo "P5-DRY prof=$PROF $PROFARGS"
    echo "P5-DRY out=$OUT"
    echo "P5-DRY resolved: $PROF $PROFARGS $LLAMA -m $M -p <prompt> -n $N --temp 0 -ngl 99 -t 8 -v > $OUT/p5.out 2>&1"
    exit 0
fi
echo "P5-START $(date -u +%H:%M:%S)"
echo "P5-BUILD $(cd "$HOME/llama.cpp" && git rev-parse --short HEAD)"
md5sum "$M" | awk '{print "P5-GGUF-MD5", $1}'
sha256sum "$PROMPT" | cut -c1-16 | awk '{print "P5-PROMPT-SHA", $1}'
md5sum "$LLAMA" | awk '{print "P5-LLAMA-MD5", $1}'
timeout 1500 "$PROF" $PROFARGS "$LLAMA" -m "$M" -p "$(cat "$PROMPT")" -n $N --temp 0 -ngl 99 -t 8 -v > "$OUT/p5.out" 2>&1
echo "P5-RC rc=$?"
grep -E "prompt eval|prompt_eval|eval time" "$OUT/p5.out" | head -4
# the guard (cloudy's fix 12-18): the kernel sum, the stated wall
# total, the coverage ratio (VALID if coverage >= 85%; the
# unaccounted remainder is always printed)
"$VENV" - "$OUT" "$PWD" <<'PYEOF'
import glob, os, re, sys
out, cwd = sys.argv[1], sys.argv[2]
wall = None
for ln in open(os.path.join(out, "p5.out")):
    m = re.search(r"prompt eval time =\s+([0-9.]+) ms", ln)
    if m:
        wall = float(m.group(1))
kernel_sum = 0.0
kernels = 0
min_start, max_end = None, None
roots = [out, cwd]
seen = set()
for root in roots:
    for csv in glob.glob(os.path.join(root, "**", "*.csv"), recursive=True):
        if csv in seen:
            continue
        seen.add(csv)
        try:
            rows = open(csv).read().splitlines()
        except Exception:
            continue
        if not rows or "end" not in rows[0].lower() or "name" not in rows[0].lower():
            continue
        hdr = [h.strip().lower() for h in rows[0].split(",")]
        try:
            si, ei = hdr.index("start"), hdr.index("end")
        except ValueError:
            continue
        for r in rows[1:]:
            cols = r.split(",")
            if len(cols) <= max(si, ei):
                continue
            try:
                s, e = float(cols[si]), float(cols[ei])
            except ValueError:
                continue
            if e > s:
                kernel_sum += (e - s)
                kernels += 1
                min_start = s if min_start is None else min(min_start, s)
                max_end = e if max_end is None else max(max_end, e)
if wall and kernels:
    # infer the trace timestamp unit from the kernel window span
    span = max_end - min_start
    unit = None
    for name, factor in (("ns", 1e6), ("us", 1e3), ("ms", 1.0)):
        if 0.5 * wall < span / factor < 2.0 * wall:
            unit = (name, factor)
            break
    if unit:
        kernel_sum_ms = kernel_sum / unit[1]
        cov = kernel_sum_ms / wall
        print("P5-COVERAGE unit=%s kernel_sum_ms=%.2f wall_ms=%.2f kernels=%d coverage=%.1f%% unaccounted_ms=%.2f valid=%s" % (
            unit[0], kernel_sum_ms, wall, kernels, cov * 100.0,
            wall - kernel_sum_ms, "YES" if cov >= 0.85 else "NO"))
    else:
        print("P5-COVERAGE unit=UNRESOLVED (span %.3g raw vs wall %.1f ms; the raw sums printed for the record) kernel_sum_raw=%.3g wall_ms=%.2f kernels=%d" % (span, wall, kernel_sum, wall, kernels))
else:
    print("P5-COVERAGE wall=NOT-PRINTED (the -n 0 fallback: the P4-identical -n 512, the prefill window attributed by the trace timestamps)")
PYEOF
ls "$OUT" | head -20
echo "P5-DONE $(date -u +%H:%M:%S)"
