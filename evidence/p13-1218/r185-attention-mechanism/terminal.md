# R185 attention mechanism read

STATUS=FILE_ONLY_PREDICTION_NOT_MEASURED BUILD=NOT_RUN GPU_RUN=NOT_RUN DECODE=FROZEN CARD=NONE PR=NOT_RUN MERGE=NOT_RUN VLLM=UNTOUCHED
BASIS=source_head=8125af89da04efeda9c314459edb220d06055fd0 wheel_md5=a88cdbbfe172c16a45470531e94c22ef reference_records=10 ours_steady_records=4
WINDOWS=reference_all_10_records_including_warmup_index_0 ours_steady_reps_1_to_4_cold_rep_0_excluded
MEASURED=reference=10.222 ms/pass ours=34.325 ms/pass excess=24.103 ms/pass launches=32_vs_31
GEOMETRY=reference_workgroup=32 ours_workgroup=128 reference_grid=15872x4 ours_grid=3072x16 reference_vgpr=256 ours_vgpr=240 reference_scratch=232 ours_scratch=288
RESOURCE=ours_dynamic_lds=32768 ours_blocks_per_cu=2 ours_register_demand=30720 reference_register_demand=8192 launched_thread_ratio=3.096774193548387
MECHANISM=our default template fixes tile=128/64/64/128 for D/BLOCK_M/BLOCK_N/BLOCK_DW with KEY128=false M_CHUNKS=1 SPLIT_COUNT=1 and a four-wave launch; reference tile=128/128/16/4 for DKQ/DV/ncols1/ncols2 and the template varies configuration
SITES=mlx/backend/rocm/flash_attention_wmma.hip:107-117,189-203,914-921,983-1019,1143-1152; evidence/p13-1218/reference-source/fattn-mma-f16.cuh:143-177,1844-1845,1931-1933,2087-2114
CAVEAT=trace LDS_Block_Size is not the runtime dynamic LDS request; no zero-LDS claim is made for the reference
PREDICTION=R185-PREDICTION-1 NOT_MEASURED model=inverse_active_blocks target_blocks_per_cu=4 target_dynamic_lds_at_most=16384 target_vgpr_at_most=128 expected_attention_share=17.1625 ms/pass expected_reduction=17.1625 ms/pass
PREDICTION_CONTEXT=residual_to_reference=6.9405 ms/pass graded_need=7.41-8.92 ms/pass; other classes must remain unchanged
FALSIFIERS=attention share above expected value, moved output digest, missed resource target, or change outside attention class
NO_SPEED_CLAIM; no build, card, PR, merge, board relabel, or anchor change
