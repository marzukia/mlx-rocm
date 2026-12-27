#!/bin/bash
# P4 (cloudy t4105, 12-18): the reference-side number - the REFERENCE
# engine's per-bucket prefill cost on the same card, same face
# (llama.cpp f10ff3b tree build-rocm - the 12-09 anchor vehicle, its
# own timing: the llama-cli prompt-eval class), one run. The guard:
# both totals stated (ours 173.1 ms (P2, the db23de31 build) + the
# reference's re-measured prompt_eval total), each side's buckets
# account for its own total prefill wall (ours: the P1 phase table
# 65.2 + 62.1 + 16.6 = 143.8 + the named state offset 29.3 ms (the
# P1CONF class) = 173.1; the reference: the total is the single
# bucket - the f10ff3b build has no per-op profiler (llama_perf_context
# carries totals only), stated). THE PRE-REGISTERED READ (cloudy):
# ratio = our current-build GEMM/dequant share (62.1 ms) over the
# reference's equivalent bucket (the total prefill - the conservative
# direction; the reference's GEMM part is not separable in this build,
# stated): ratio <= 1.0 -> the matmul lever is DEAD on a real
# comparison and the target is attention (value-staging 30.52%);
# ratio >= 1.15 -> the lever is LIVE and the prize is (ours - theirs)
# ms, sized before anything is built; between 1.0 and 1.15 ->
# unjudged, say so, do not split it. One run, phi4, ~1-2 min, nohup
# so a dropped ssh cannot stall it.
set -u
LLAMA=${LLAMA-$HOME/llama.cpp/build-rocm/bin/llama-cli}
M=${M-$HOME/.cache/huggingface/hub/models--unsloth--Phi-4-mini-instruct-GGUF/snapshots/78eb92a46fc37e6b524df991ed9aca9bc6aa7b80/Phi-4-mini-instruct.Q8_0.gguf}
PROMPT=${PROMPT-$HOME/mlx-rocm/harness/battery/identity_prompt.txt}
OUT=${OUT-/tmp/p4}
[ -n "$LLAMA" ] || { echo "P4-ABORT LLAMA empty"; exit 1; }
[ -n "$M" ] || { echo "P4-ABORT M empty"; exit 1; }
[ -n "$PROMPT" ] || { echo "P4-ABORT PROMPT empty"; exit 1; }
[ -n "$OUT" ] || { echo "P4-ABORT OUT empty"; exit 1; }
mkdir -p "$OUT"
cd "$HOME/mlx-rocm"
echo "P4-START $(date -u +%H:%M:%S)"
echo "P4-BUILD $(cd "$HOME/llama.cpp" && git rev-parse --short HEAD)"
md5sum "$M" | awk '{print "P4-GGUF-MD5", $1}'
sha256sum "$PROMPT" | cut -c1-16 | awk '{print "P4-PROMPT-SHA", $1}'
timeout 1500 "$LLAMA" -m "$M" -p "$(cat "$PROMPT")" -n 512 --temp 0 -ngl 99 -t 8 -v > "$OUT/p4.out" 2>&1
echo "P4-RC rc=$?"
grep -E "prompt_eval|eval =|prompt eval|llama_model_load" "$OUT/p4.out" | head -6
echo "P4-DONE $(date -u +%H:%M:%S)"
