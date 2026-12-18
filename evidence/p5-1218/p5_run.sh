#!/bin/bash
# P5 (cloudy-approved 12-18, the reference-side bucket split, the honest
# route as proposed - not a substituted denominator): the f10ff3b
# reference vehicle's per-op prefill split, same gguf, same prompt,
# one run. EVIDENCE BEFORE BUILD (on the record, the GATE-CHANGELOG P3f
# pre-run entry): the f10ff3b tree carries NO op-level profiling build
# flag (the GGML_PERF class is absent: grep across ggml/src + src +
# include = 0 hits, the full ggml CMake option list checked - no such
# option; llama_perf_context carries totals only, the P4 record
# stated). THE HONEST OP-LEVEL ROUTE ON THIS VEHICLE (proposed to
# cloudy, his go before the GPU run): rocprof (the kernel trace,
# /opt/rocm/bin, present on the box) on the P4 command with -n 0 (the
# clean prefill-only attribution: the prompt-eval window is the whole
# run, no decode kernels to subtract; the same vehicle, the same
# gguf, the same prompt, the same flags otherwise - the P4 command
# verbatim with -n 512 -> -n 0). THE GUARD (the P4 guard, unchanged):
# the summed prefill kernel time must account for the run's own stated
# prompt-eval total, or the split is void. THE BINARY DIGEST is
# stamped (the P4 vehicle: build f10ff3b, the build-rocm binary, the
# llamacli md5 in the log - the comparison is attributable). FALLBACK
# (if -n 0 does not print the prompt-eval total): the P4-identical
# -n 512 under rocprof, the prefill window attributed by the trace
# timestamps (stated). The GPU run queues behind P3f (the one-holder
# discipline). One run, phi4, ~1-2 min, nohup so a dropped ssh cannot
# stall it.
set -u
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
ls "$OUT" | head -20
echo "P5-DONE $(date -u +%H:%M:%S)"
