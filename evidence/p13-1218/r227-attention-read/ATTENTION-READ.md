# R227 zero-card attention read

STATUS=R227_ZERO_CARD; DUE=2026-12-23T04:35Z; CARD=0; BUILD=NOT_STARTED; DECODE=FROZEN; ANCHORS=UNCHANGED; VLLM=UNTOUCHED; PR14=OPEN_ff7bb258_UNCHANGED.
CLEAN_BASIS=FIX 42.82664688888889 ms/pass across 31 launches = 1.3815047383512544 ms/launch; REFERENCE 9.413507888888887 ms/pass across 64 launches = 0.14708606076388886 ms/launch. The populations are different and are not blended.
TOTAL_GAP=33.413139 ms/pass; PER_LAUNCH_GAP=1.2344186775873656 ms; the gross 31-launch price ceiling is 38.266979005208334 ms/pass, not a valid attribution because REFERENCE has 64 launches.

## Why one launch is about ten times as expensive

FIX source=mlx/backend/rocm/flash_attention_wmma.hip:106-150 defines BM=BN=64, DW=128, four 16-row waves, and 128 RDNA threads. Lines 173-215 stage Q/K in LDS and place S/V in global scratch; lines 193-196 allocate D_TILES f32 output fragments; lines 242-310 perform QK, score stores, and synchronization. Lines 590-595 request exactly 32,768 B of dynamic LDS. Lines 633-654 form the grid and scratch allocation, and lines 679-687 launch it. The banked trace has grid=(3072,16,1), workgroup=(128,1,1), VGPR=160, so actual workgroups=(3072/128)*16=384 per launch.
REFERENCE_EXT source=<REFERENCE>/fattn-mma-f16.cuh:177 selects the RDNA 128-thread, occupancy-2, 64-query-column configuration; lines 1844-1846 define the launch bounds, and lines 2087-2115 select Q_in_reg, one-stage K/V, and the shared-memory formula. The trace has grid=(8192,4,1) or (7680,4,1), workgroup=(32,4,1), VGPR=256, so actual workgroups=256 or 240 per launch. The head/block packing is therefore different, not merely a different host-launch count.
REFERENCE_TILE is auxiliary geometry, not part of the 9.413508 ms clean-basis total. <REFERENCE>/fattn-tile.cuh:280 selects 64 threads, occupancy 8, nbatch_fa=32, and nbatch_K=64; lines 706-708 and 779-835 define the 2-query tile and shared KQ layout. Its trace has grid=(32,16,24), workgroup=(32,2,1), VGPR=128, and LDS=5,632 B, or 12,288 actual workgroups per launch.
FINDING=the 9.4x per-launch difference is explained by tile shape, head/block packing, register blocking, and score-tile traffic together. Launch count alone cannot explain it: FIX has fewer host launches but more work per launch.

## Prices against the prize and need

- TOTAL_ATTENTION_GAP=33.413139 ms/pass against the 24-33 ms prize and the 7.41-8.92 ms need.
- GROSS_PER_LAUNCH_PRICE_CEILING=38.266979005208334 ms/pass; it is an upper bound, not an attribution.
- HEAD_BLOCK_PACKING_SENSITIVITY=14.275548962962965 ms/pass at 256 reference-ext blocks and 16.059992583333333 ms/pass at 240 blocks, if my 384 blocks were reduced at unchanged per-block cost. These are sensitivities, not measurements.
- REGISTER_BLOCKING_MODEL=0 ms/pass for the primary ext comparison because both effective occupancy models are 2; the alternative tile model from 2 to 8 blocks prices 10.706661722222222 ms/pass. Register blocking alone does not explain the primary gap.
- SCORE_TILE_TRAFFIC_ESTIMATE=8.51 ms/pass from the R219 arithmetic: 31*384*16 tile passes at 80 KB per pass and about 1.79 TB/s. R219c instead measured a -11.919524999999993 ms regression with a 49,152 B local share, so this is not a banked saving.
- NEED_TARGET=33.906646888888886 ms/pass for the upper 8.92 ms need; LOWER_NEED_TARGET=35.41664688888889 ms/pass for 7.41 ms.

DEAD_ROUTES=score-tile local staging (R219c regression), chunked K=8192 (existing R26a2/R26a3/R26a5 records), and the R211 tile layout at about 46 percent slower (paired gains -49.419497500 and -48.447913000 ms). R68 BM=32 is also excluded: its output stream was ef2c736bce554072 instead of adc48af7fc0a03dc and no wall was scored.

## Candidates and predictions

CANDIDATE_A=REFERENCE_EXT_Q_IN_REG_16x4. PROPOSED_LOCAL_SHARE=19,712 B from fattn-mma-f16.cuh:2106-2115: KV+mask=17,408+2,304 B, with Q_in_reg and the combine alternative at 17,408 B. CEILING=32,768 B. RESIDENCY_RAW_LDS_BLOCKS=floor(65,536/19,712)=3; REGISTER_BLOCKS=floor(65,536/(128*256))=2; REFERENCE_OCCUPANCY_CAP=2; EFFECTIVE_CO_RESIDENCY=2, so no occupancy gain is claimed. PREDICTION_A=ATTENTION_CLASS<=33.906646888888886 ms/pass with identical stream and logits, implying per-launch<=1.0937628028673834 ms. This is one discriminating prediction, not a measured saving.
CANDIDATE_B=REFERENCE_TILE_2x32_64_THREAD. PROPOSED_LOCAL_SHARE=5,632 B; CEILING=32,768 B. RESIDENCY_RAW_LDS_BLOCKS=floor(65,536/5,632)=11; REGISTER_BLOCKS=floor(65,536/(64*128))=8; REFERENCE_OCCUPANCY_CAP=8; EFFECTIVE_CO_RESIDENCY=8. PREDICTION_B=ATTENTION_CLASS<=32.119985166666666 ms/pass under the labeled 2-to-8 occupancy model, falsified if final VGPR>128 or effective co-residency<8. B is not funded because it uses the auxiliary tile population and carries the R68 output-order risk.
FUND=A_REFERENCE_EXT_Q_IN_REG_16x4. It matches the primary 64-launch reference decomposition and tests the per-launch gap directly. NO_MEASURED_CANDIDATE_PRICE_ABOVE_NEED is claimed; A and B are predictions. If the next order declines the build, the only live item is the accuracy trade at the operators call at no machine cost.

FILE_ITEMS=the child probe now prints R70-FLAG with the actual MLX_ROCM_LAYOUT_FUSED_STAGING value and records flag_value_actual in its payload. Empty steady wall fields print NOT_RUN in the probe, and the R226 driver and preserved R226 JSONs use NOT_RUN for skipped wall fields and wall_status. These are source and artifact corrections; no child execution is claimed in this zero-card read.
NEXT=only after Cloudy rules on this page may a candidate build be ordered. No build, card, decode, anchor, vLLM, or PR change is made here.
