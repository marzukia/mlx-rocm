# R129 Step 1 CPU audit

TIP=94f12aa08d118b66c53d2262b2abbe940b3a7137; ANALYSIS_DEVICE=cpu; GPU_USED=false; NO_BUILD_YET=true.
MECHANICAL_LIST=step1-candidates.txt; it contains every grep hit for blockIdx.y, q_start, q_valid, q_idx, grid.y, and gridDim.y plus the shared/global offset and K-block handoff sites.
CHALLENGE_TO_CLOUDY: rows32 is one K block, not 31. r127_repeat.py defines rows32 with rows=32, and the saved arrays have shape [1,24,32,128]. With qL=kL=32 and retile BLOCK_M=BLOCK_N=32, q_start=0, last_q=31, max_k_allowed=31; k_start=0 runs and the next loop test 32<32 is false. The first M block of every causal case likewise runs one K block, while later M blocks run multiple K blocks.
PROVENANCE: f8a9c24 added __threadfence(); __syncthreads(); after pend(7) at the end of the K/V loop as the R94 K-block scratch handoff. d4428f7 removed both lines. The current tip has only __syncthreads(); pend(7); at flash_attention_wmma.hip:515-517.
SITE_NAMED: flash_attention_wmma.hip:513-517, the end-of-K-loop global S/V scratch handoff after P@V and before the next K block reuses S_global/V_global.
CORRECTION: restore __threadfence(); __syncthreads(); after pend(7), matching f8a9c24; no other kernel change.
DISCRIMINATING_PREDICTION: on the corrected wheel all nine launched cases, including heads_single and heads_grouped, are bitwise equal to the same-input flag-off control; d32/d96 remain equal controls. Any launched-case failure falsifies this site and stops the session before identity or wall.
MECHANISM: the first 32 rows are exact because the causal first M block has no subsequent K-block handoff; later rows cross the global S/V reuse boundary. Deterministic repeats do not clear a missing memory fence. The smaller heads_single grid is consistent with its partial-exact outlier, and the strict sweep will test that prediction rather than assume it.
