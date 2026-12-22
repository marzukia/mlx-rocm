# R210 priced attention candidate list

STATUS=DATA_ONLY; CARD=ZERO; BUILD=NONE; DECODE=FROZEN; PR=UNCHANGED; ANCHOR=UNCHANGED; NO_SPEED_SENTENCE=true.
GRADED_SHAPE=977 prompt rows; the 978-row probe shape is reported separately and is not substituted for the graded shape.
ATTENTION_EXCESS_DENOMINATOR=24.103 ms/pass; TOTAL_KERNEL_EXCESS_CONTEXT=25.564 ms/pass; all prices are banked ceilings or phase allocations, not new wall measurements.

EXCLUDED_BUILT_NEGATIVES:
- Aliased four-slot reference partition: mlx/backend/rocm/flash_attention_wmma.hip:204,781-789,1022,1061,1091; words differ; no timed card.
- Bijection-corrected three-slot partition: mlx/backend/rocm/flash_attention_wmma.hip:983-1014,1167-1169 and the GQA-derived slot sites; words differ and the measured region is 17.4538 ms/pass slower; no timed card.

PRICED_CANDIDATES:
- C1 MULTIPLY_TILE_LAYOUT: 9.535 ms/pass allocated from the shipped phase share; shape-only because shipped per-rep coverage reaches 0.803483 outside the 85-100% band. Sites: mlx/backend/rocm/flash_attention_wmma.hip:983-1019 and :637-680. Prediction: reducing the multiply phase preserves stream adc48af7fc0a03dc and keeps at least 63 of the control top-64 words inside the candidate top-64.
- C2 SOFTMAX_RESCALE_NORMALIZATION: 6.877 ms/pass allocated from the shipped phase share; shape-only on the same coverage evidence. Sites: mlx/backend/rocm/flash_attention_wmma.hip:580-607, :689-702, and :876-892. Prediction: the median magnitude ratio moves from 0.2330 toward 1.0000 and the 19% sign-flip rate falls while the generated words remain identical.
- C3 SPLIT_COMBINE_VARIANT: 7.691 ms/pass allocated from the shipped remaining phase share; shape-only on the same coverage evidence. Sites: mlx/backend/rocm/flash_attention_wmma.hip:778-789 and :842-892. Prediction: unnormalized partials with a global-max single division reproduce the control words; if the ratio remains near 0.2330, this site is exonerated.
- C4 UNBUILT_PARTITION_VARIANTS: 24.103 ms/pass ceiling, not a measured gain. Sites: mlx/backend/rocm/flash_attention_wmma.hip:983-1014 and :1167-1169. Prediction: split-2, split-8, single-launch grid-depth, deferred-conversion, and alternate row-tile variants preserve exact GQA pairing and restore the control stream without reintroducing writer aliasing.

PHASE_ALLOCATION_DENOMINATOR=24.103 ms/pass. Shipped multiplies share=39.558462568848135% -> 9.535 ms/pass; shipped softmax-rescale share=28.53330511501249% -> 6.877 ms/pass; shipped remaining share=31.90823231613937% -> 7.691 ms/pass. Shipped aggregate coverage=0.9086732239090716 and per-rep minimum=0.8034827897445473, so every shipped phase allocation is SHAPE_ONLY. Candidate multiplies share=26.169026334189716% -> 6.308 ms/pass; candidate softmax-rescale share=35.97345410963595% -> 8.671 ms/pass; candidate remaining share=37.857519556174335% -> 9.125 ms/pass. Candidate aggregate coverage=0.9272313425803069 and per-rep minimum=0.9214419143259107, inside the 85-100% band, but the route is RETIRED for STAGE_RECONCILIATION_OUTSIDE_0.90-1.10; these are not wall claims.

CLASS_SHARE_OF_ATTENTION_EXCESS_DENOMINATOR=24.103 ms/pass: matrix=4.075/24.103=16.907%; prompt attention=24.103/24.103=100.000%; small ops=0.593/24.103=2.460%; swiglu=-1.934/24.103=-8.024%. CLASS_SHARE_OF_TOTAL_KERNEL_EXCESS_DENOMINATOR=25.564 ms/pass, context only: matrix=15.940%; prompt attention=94.285%; small ops=2.320%; swiglu=-7.565%. The class table has no coverage field; no coverage claim is inferred for it.

REFUTED_NOT_CANDIDATE:
- Resource-shape occupancy repair: R185 predicted 17.1625 ms/pass reduction at mlx/backend/rocm/flash_attention_wmma.hip:107-117, :189-203, :914-921, :983-1019, and :1143-1152, but four banked pairs measured only 1.125-1.146 ratios against the 2.000 inverse-blocks model. It is not re-sold as a candidate.

SOURCE_BANKS=r184a RULING-4261/4265 class partition; r185 RULING-4264 resource refutation; r187-r188 RULING-4282 through 4288 partition screens and reads; r150 phase and coverage records. No build, card, PR move, merge, anchor change, board relabel, decode, or vLLM operation was performed for this page.
