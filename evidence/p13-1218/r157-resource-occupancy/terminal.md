# R157 resource and occupancy page

STATUS: READ_ONLY_NO_CARD_ANALYSIS_BANKED. SOURCE_WHEEL=e91103079fb250d037b8374f313ea9e0. BUILD=false. PRODUCT_CHANGE=NONE. GPU_RUN=false. PR=NONE. MERGE=NONE. VLLM=UNTOUCHED.
CAPACITY_MODEL: reported_cus=32, reported_warp=32, lds_capacity_bytes=65536, register_capacity=65536. Direct blocks-per-CU values come from the existing HIP occupancy query; the register capacity is a labelled budget model.
FACE phi4-mini: WMMA compiler_vgpr=164 trace_vgpr=168 dynamic_lds=32768 direct_blocks_per_cu=2 grid={'X': 3072, 'Y': 16, 'Z': 1} actual_blocks=384 waves=1536.
FACE phi4-mini: VECTOR compiler_vgpr=31 trace_vgpr=32 total_lds=4608 predicted_blocks_per_cu=2 grid={'X': 24576, 'Y': 1, 'Z': 1} actual_blocks=24 waves=768.
ANSWER phi4-mini: local_memory_binding=true register_co_limit=false current_ratio_to_reference=7.401665453 occupancy_alone_explains_ratio=false.
PREDICTION phi4-mini: counter=local_memory_and_registers; blocks_per_cu=2->4; required_lds_at_most=16384; required_vgpr_at_most=128; predicted_ms_per_launch=0.5461533387096774; signed_ms_per_layer_move=-0.5461533387096774; ms_per_pass_reduction_at_observed_launches=16.9307535; remaining_ratio_to_reference=3.7008327264685645.
LOCAL_ONLY phi4-mini: target_lds=16384; predicted_blocks_per_cu=3; predicted_ms_per_launch=0.7282044516129033; signed_ms_per_layer_move=-0.3641022258064516.
FACE llama32-3b: WMMA compiler_vgpr=230 trace_vgpr=232 dynamic_lds=32768 direct_blocks_per_cu=2 grid={'X': 3072, 'Y': 16, 'Z': 1} actual_blocks=384 waves=1536.
FACE llama32-3b: VECTOR compiler_vgpr=32 trace_vgpr=32 total_lds=4608 predicted_blocks_per_cu=2 grid={'X': 24576, 'Y': 1, 'Z': 1} actual_blocks=24 waves=768.
ANSWER llama32-3b: local_memory_binding=true register_co_limit=true current_ratio_to_reference=6.712475375 occupancy_alone_explains_ratio=unknown.
PREDICTION llama32-3b: counter=local_memory_and_registers; blocks_per_cu=2->4; required_lds_at_most=16384; required_vgpr_at_most=128; predicted_ms_per_launch=0.4811972222222222; signed_ms_per_layer_move=-0.4811972222222222; ms_per_pass_reduction_at_observed_launches=12.992325; remaining_ratio_to_reference=3.356237687601813.
LOCAL_ONLY llama32-3b: target_lds=16384; predicted_blocks_per_cu=2; predicted_ms_per_launch=0.9623944444444444; signed_ms_per_layer_move=0.0.
LAUNCH_ENUMERATION: launch-enumeration.csv contains 31 phi4 rows and 27 llama32 rows from rep=1, with dispatch IDs, grid dimensions, workgroup width, timestamps, and timestamp sequence. No layer identifier is inferred.
SCOPE: no card, no build, no product-source change, no PR, no merge, no vLLM operation, and no anchor change.
