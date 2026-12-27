# R36 no-build softmax structural read

STATUS: READ_ONLY_NO_BUILD_NO_CARD_NO_GPU. Source tip before this bank: 9a19e80. R35 wheel MD5: 50a0925663a0b98c6d6d47e49afdf8c6. No build, no GPU run, no PR, no merge, no vLLM change.

CONTROL CHECK: GATE-CHANGELOG.md:570 at 9a19e80 is the R34 corrected-session admission-fail row. It does not contain an R2 rescale-removal wall pair. The selected difference is score/accumulator residency, not the rescale pass, so no R2 wall is substituted for a new measurement.

OUR PHASE: phase 3 is the online softmax at mlx/backend/rocm/flash_attention_wmma.hip:547-607. The phase-2 to phase-3 boundary is pend(2)/pbegin() at :541-542; phase 3 ends at pend(3)/pbegin() at :610-611. The row expression is row=wave*WT+r_local at :552-554, with WT=16 and WAVE=WARP_SIZE at :154-167. On the graded RDNA 128-thread launch, M_TILES=4 and wave=0..3, so row=0..63; q_idx=q_start+row and valid=q_idx<params.qL at :554-555. Rescale is phase 4 at :612-681, with pend(4)/pbegin() at :680-681.

REFERENCE: the vendored reference performs its max/exp/sum passes at evidence/p13-1218/reference-source/fattn-mma-f16.cuh:696-742 for cols_per_warp==8 and :773-835 for the other layout. It forms KQ_max_scale and updates KQ_rowsum at :838-850. It scales VKQ_C register fragments directly at :852-905, with the AMD WMMA branch at :875-894.

ONE DIFFERENCE: our kernel stages scores in S_global and performs a cooperative row-wise max/sum with warp shuffles at mlx/backend/rocm/flash_attention_wmma.hip:547-607. The vendored reference keeps KQ/VKQ in register fragments and applies the max-scale directly to VKQ_C at evidence/p13-1218/reference-source/fattn-mma-f16.cuh:696-742 and :838-905. This is one residency/ownership difference, not a claim that the softmax mathematics differ.

RANKING BASIS: the banked FA_PROFILE inflated state has median softmax=32.371085006763934% and S GEMM=19.65758565249392% at evidence/p13-1218/r34-zero-base/arm/results/phase-summary.json. R35 was accepted by Cloudy as an instrument finding and VOID as a phase mix. These shares rank the phases; they are not multiplied into the graded attention wall.

PREDICTED_MS: 27.502-28.500 ms is the existing measured graded attention-class ceiling/context, not a predicted candidate saving. PREDICTED_SAVING_MS=UNPRICED because R36 ran no same-wheel paired wall. The 32.371085% and 19.657586% inflated-state shares are ranking basis only and are not used as multipliers.

DISCRIMINATING PREDICTION: a register-resident score/accumulator form must remove the S_global row-staging path and preserve the output pins; a same-wheel paired wall must then show whether the residency change reduces the 27.502-28.500 ms class. No build is authorized by this read.

SUPERSESSION (Cloudy 13:35Z): R36 is accepted as a read, and PREDICTED_SAVING_MS=UNPRICED is confirmed. The pooled 32.37% ranking basis is superseded by the corrected R35 bank: the measured rep ranks S GEMM at 40.0002% and softmax at 20.0273%. Cloudy also found the already-built but unmeasured R111 register-resident branch and ordered R37 plus R38; those orders are tracked separately.
