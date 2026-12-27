EXACTNESS: NO_REASSOCIATION; NO_WIDTH_CHANGE; f32 s_acc and the existing S_global/softmax path are retained; d-then-n MMA order and dtype are unchanged.

# R40c instruction/fragment rewrite price

STATUS: FILE_READ_COMPLETE; NO_CARD; NO_BUILD; NO_GPU_RUN; R40C_REWRITE_PRICE.

PROVENANCE: SOURCE_ANCHOR_COMMIT=9d81a9da7e1d5644b904bc5820bfd442469df01a; every our-source and vendored-reference line range below is re-anchored at that commit. At that commit the record-line product diff 84c7cf7..9d81a9d -- mlx/ python/ is empty and register_score count is zero. Our source is mlx/backend/rocm/flash_attention_wmma.hip. The vendored reference is evidence/p13-1218/reference-source/fattn-mma-f16.cuh. Price inputs are the R35 unprofiled phase bank and the R22 fragment-price bank. No new measurement was made.

1. GRADED INNER LOOP:
- Constants are WT=16, BLOCK_M=64, BLOCK_N=64, BLOCK_DW=128, D=128, N_TILES=4, DW_TILES=8, and N_DCHUNKS=1 at flash_attention_wmma.hip:130-153. The graded non-KEY128 S-GEMM n-loop is at :505-516, enclosed by the d-loop at :499-516. The enclosing d-loop has DW_TILES=8 trips and the n-loop has N_TILES=4 trips. The former incorrect citation :523-560 is the softmax row-max reduction, whose reduction loop starts at :552; it is not the graded S-GEMM loop.
- COUNT_DERIVATION at the source anchor: for one fixed output tile, each of the 8 d-iterations performs one K load at :512-513 and one mma_sync at :514, reproducing 8 K loads and 8 mma_sync calls. The Q load at :501-503 is inside the d-loop but outside the n-loop, so it occurs 8 times per wave and touches each output tile 8 times; with four n-tiles sharing it, the attributed per-tile total is 8 K + 8 Q = 16 fragment loads. Across the wave, 8 x 4 = 32 mma_sync calls and 32 K loads, plus 8 actual Q loads = 40 fragment loads.
- Per output tile, the d loop executes 8 mma_sync calls and 8 K fragment loads. Eight Q fragment loads touch that tile; because one Q fragment is shared by four N tiles, the attributed total is 16 fragment loads, while the exclusive K-only count is 8.
- A 16x16 half fragment has nominal payload 512 B. Per output tile, K payload is 4096 B and attributed payload with shared Q is 8192 B. Actual per-wave totals are 32 mma_sync calls, 8 Q loads plus 32 K loads, 40 fragment loads, and 20480 B nominal payload.
- s_acc remains in registers and is not reloaded. Q is staged outside the K-block loop, but q_frag is reloaded for every D iteration. K2_sh is comment-only at this record tip; the executable path loads KV_sh on every K-block iteration. Tile staging is nominally 16384 B per workgroup per K block.
- LDS transaction bytes, padding expansion, and issue latency are UNPRICED. The byte figures are nominal fragment payload, not measured transactions.

2. VENDORED REFERENCE FORM:
- The RDNA configuration at fattn-mma-f16.cuh:174-177 selects DKQ=128, DV=128, ncols=64, 128 threads, nbatch_fa=64, and Q_in_reg=true. The k0 loop at :591-603 has one trip for DKQp/2=64 and nbatch_K2=64; the i_KQ_00 loop at :608-627 has four output-tile trips (64/(1*16)); the inner k_KQ_0 loop at :611-626 has eight K-slice trips (64/8). One fixed output tile therefore has 8 K fragment loads and 8 mma calls; four output tiles give 32 each per wave. Q_B is register-resident across the K loop, so inner-loop Q fragment loads are zero.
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
- The source window at flash_attention_wmma.hip:684-707 contains scalar f32-to-bf16 conversion issue and latency, S_global reads, KV_sh LDS writes, thread-fence and workgroup visibility synchronization, and phase-stamp instrumentation with accumulator sink work. COUNT_DERIVATION: the conversion loop at :692-699 has per_t=32 iterations per thread for CHUNK_M=64, CHUNK_N=64 and NTHREADS=128; the enclosing half loop at :543 has KEY_CHUNKS=1 trip for the graded non-KEY128 shape. These are source loop bounds, not measured latency or byte counts. These are MECHANISM_CANDIDATES_ONLY, not a price.
- P@V fragment loads and mma_sync begin after pend(5)/pbegin() at :706-707 and are excluded from phase 5.

BANK: r40c_price.py and analysis.json reproduce the counts and arithmetic. This file-only correction claims no build, GPU run, PR, merge, anchor percentage, or operator percentage.
