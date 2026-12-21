EXACTNESS: NO_REASSOCIATION; NO_WIDTH_CHANGE; f32 s_acc and the existing S_global/softmax path are retained; d-then-n MMA order and dtype are unchanged.

# R40c instruction/fragment rewrite price

STATUS: FILE_READ_COMPLETE; NO_CARD; NO_BUILD; NO_GPU_RUN; R40C_REWRITE_PRICE.

PROVENANCE: record tip 851ca4ad3e55b8149e6a2dd8b0f8035f03aa6243; product diff 84c7cf7..HEAD -- mlx/ python/ is empty and register_score count is zero. Our source is mlx/backend/rocm/flash_attention_wmma.hip. The vendored reference is evidence/p13-1218/reference-source/fattn-mma-f16.cuh. Price inputs are the R35 unprofiled phase bank and the R22 fragment-price bank. No new measurement was made.

1. GRADED INNER LOOP:
- Constants are WT=16, BLOCK_M=64, BLOCK_N=64, BLOCK_DW=128, D=128, N_TILES=4, DW_TILES=8, and N_DCHUNKS=1 at flash_attention_wmma.hip:130-153. The graded non-KEY128 loop is at :499-516.
- Per output tile, the d loop executes 8 mma_sync calls and 8 K fragment loads. Eight Q fragment loads touch that tile; because one Q fragment is shared by four N tiles, the attributed total is 16 fragment loads, while the exclusive K-only count is 8.
- A 16x16 half fragment has nominal payload 512 B. Per output tile, K payload is 4096 B and attributed payload with shared Q is 8192 B. Actual per-wave totals are 32 mma_sync calls, 8 Q loads plus 32 K loads, 40 fragment loads, and 20480 B nominal payload.
- s_acc remains in registers and is not reloaded. Q is staged outside the K-block loop, but q_frag is reloaded for every D iteration. K2_sh is comment-only at this record tip; the executable path loads KV_sh on every K-block iteration. Tile staging is nominally 16384 B per workgroup per K block.
- LDS transaction bytes, padding expansion, and issue latency are UNPRICED. The byte figures are nominal fragment payload, not measured transactions.

2. VENDORED REFERENCE FORM:
- The RDNA configuration at fattn-mma-f16.cuh:174-177 selects DKQ=128, DV=128, ncols=64, 128 threads, nbatch_fa=64, and Q_in_reg=true. The loop at :606-627 uses four output-tile iterations and eight K slices, giving 32 mma calls and 32 K fragment loads per wave. Q_B is register-resident across the K loop, so inner-loop Q fragment loads are zero.
- Per output tile, the reference has 8 mma calls and 8 K fragment loads, with zero inner-loop Q loads and 4096 B nominal K payload. Per wave, the nominal K payload is 16384 B. Q_B preload count and bytes are outside this score-loop count and remain UNPRICED.
- AMD WMMA tile declarations at :1061-1063 and :1102-1104 use 16x8 half2 fragments, also nominally 512 B. The reference keeps KQ/VKQ in register fragments and scales VKQ_C directly at :838-920; our path stores S_global and performs scalar softmax/rescale before P conversion at flash_attention_wmma.hip:523-560 and :684-707. The reference dtype is f16 and our dtype is bf16, so this is a structural comparison, not a bit-exactness proof.

3. MECHANISM BOUND AND PRICE BASIS:
- GATE_NEED_MS=17.80.
- REFERENCE_RATE_CEILING_CONTEXT_MS=19.0711138 from evidence/p13-1218/r22-fragment-read/price.json, ruling.only_surviving_ceiling_ms. CEILING_MINUS_GATE_NEED_ARITHMETIC_MS=1.2711138 is arithmetic context only, not a saving.
- PHASE_SHARE_PERCENT=40.11003371478663 from evidence/p13-1218/r35-unprofiled/run/results/phase-summary.json. It is R35_UNPROFILED_RANKING_ONLY and is NOT_USED_IN_PRICE. PHASE_SHARE_DERIVED_PRICE_MS=UNPRICED_NO_PAPER_MULTIPLICATION.
- MEMBER_PRICE_MS=UNPRICED. The figure rests on REFERENCE_RATE_CEILING_CONTEXT_ONLY; no ceiling is sold as a saving and no class share is multiplied into a price.

4. DESIGN-STAGE EXACTNESS AND FALSIFICATION:
- The proposed member is Q_FRAGMENT_HOIST_WITH_FROZEN_ACCUMULATION_ORDER. It keeps f32 s_acc, the existing S_global/softmax path, d-then-n MMA order, and dtype unchanged. It does not re-associate accumulation and does not change widths.
- DISCRIMINATING_PREDICTION: a same-wheel capped run with exact pins produces a positive paired wall gain beyond the corrected post-outlier 3x band. Any logits delta or a gain inside that band falsifies the member.

5. P CONVERT OPEN QUESTION:
- R39 attributes 2.7291552795767833 ms to P convert while its byte-traffic upper bound is 0.1634372648044693 ms, a 16.7x mismatch. Both are ranking/context values, not a price.
- The source window at flash_attention_wmma.hip:684-707 contains scalar f32-to-bf16 conversion issue and latency, S_global reads, KV_sh LDS writes, thread-fence and workgroup visibility synchronization, and phase-stamp instrumentation with accumulator sink work. These are MECHANISM_CANDIDATES_ONLY, not a price.
- P@V fragment loads and mma_sync begin after pend(5)/pbegin() at :706-707 and are excluded from phase 5.

BANK: r40c_price.py and analysis.json reproduce the counts and arithmetic. No build, GPU run, PR, merge, anchor percentage, or operator percentage is claimed before Cloudy's ruling.
