#!/bin/bash
# P11.1 (cloudy P10 ruling, the sensitivity arm): the K=8 sync build.
# The tree is already at 9ad28c3 (the GGML_PERF_SYNC8 patch, committed,
# env-gated default OFF, the capture guard, the load/store atomic form).
# Fresh build dir build-rocm-p11b (cmake + make -j16), md5 the binary.
set -uo pipefail
V=$HOME/llama.cpp
E=$V/evidence/p11-1218
mkdir -p "$E"
echo "P11B-START $(date -u +%H:%M:%S)"
cd "$V" || exit 1
git log --oneline -1
md5sum build-rocm-perf2/bin/llama-server 2>/dev/null
md5sum build-rocm/bin/llama-server 2>/dev/null
cmake -S . -B build-rocm-p11b > "$E/p11b_cmake.log" 2>&1
echo "P11B-CMAKE rc=$?"
cd build-rocm-p11b || { echo "P11B-CD-FAIL"; exit 1; }
make -j16 > "$E/p11b_make.log" 2>&1
echo "P11B-MAKE rc=$?"
md5sum bin/llama-server
echo "P11B-DONE $(date -u +%H:%M:%S)"
