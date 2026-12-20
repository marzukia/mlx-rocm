# R110 fused-unpack brief

STATUS: GO ordered by Cloudy; 4 card minutes for one stamped build and one paired UNPROFILED control/candidate session.

CANDIDATE: branch candidate/r110-fused-unpack, based on unchanged control d4428f7d9473a36ad9015d6aa018ed0bcfb541ca. The opt-in MLX_ROCM_QMM_FUSED_UNPACK flag selects the existing qmm_wmma_dense_kernel at mlx/backend/rocm/quantized/qmm_wmma_kernel.hip:44, so packed weights, scales, biases, BF16 inputs, accumulation order, and rounding stay on the fused path. Default dispatch is unchanged. The R109 64x64 traffic model remains 2,048 B packed input and 8,192 B output per tile.

SHAPE NOTE: the established phi4-mini q8full control shape is 8-bit in the R87 trace. The ordered 4-bit tile arithmetic is a traffic model, not a claim that this face is 4-bit; the run must print the actual bits and kernel names.

PREFLIGHT: before the run, print the candidate commit id and both ls-remote lines for origin and /srv/fleetwork/mlx-rocm.git. The control wheel is 23039c8fa8777db8ec83763fef442fc0 at d4428f7; the candidate library md5 comes from the stamped build. Use gpu.lock.1 and TMPDIR=/var/tmp.

MECHANISM GATE: prove presence from the trace by kernel name. The separate unpack kernel must DROP from about 295 launches per pass toward near zero. If it does not fall, stop and report; do not quote a wall.

IDENTITY GATE: the UNPROFILED control and candidate legs must match token streams and logits digests in the same session. Print both digests per arm. Profiled numbers are context only.

CLASS GATE: use the nine-pass clean basis, divisor=9, with the largest-inter-kernel-gap boundary, 666 prefill rows, and 125 matrix launches per pass. BAR: matrix plus unpack falls from 70.98 to 66.00 or below ms/pass; the ordered session spread is 67.46-68.33 ms/pass and the reference ceiling is 60.68 ms/pass fused. Print the bar and ceiling on the same terminal line.

R106 SWING: control=68.327991 and candidate=79.929999 ms/pass at identical 125 launches is an INSTRUMENT_WARNING until a same-session unchanged-matrix control explains it; it is not proof of a matrix mechanism.

TERMINAL RULE: print build START/DONE and library md5, session START/DONE including aborts, and no percentage or wall sentence. Bank the terminal with the R110 brief and quote git ls-files output. PR #14 remains untouched: no merge, merge-table change, decode, answer-key change, anchor change, or vLLM change.

R110-BRIEF-SESSION-DONE failed=0 card_minutes=0
