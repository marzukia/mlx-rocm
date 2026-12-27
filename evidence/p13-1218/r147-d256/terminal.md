# R147 terminal

STATUS: SECOND_BUILT_NEGATIVE_MEMBER_PARKED; FAMILY_STATUS=PARKED-OPEN; BUILD=false; PRODUCT_CHANGE=NONE.
PROVENANCE: wheel_md5=5fb3dee0c7682c98bb443c9a7b23d135; source_head=89b39a4b1fb1fa91523c153d5bbca00fe922ff36; flag0_rc=0; flag1_rc=0; case=d256.
BITWISE: case=d256 bitwise_equal=false max_abs=0.03125 entries_above_1e-3=485052 total_entries=6008832.
ROW_PROFILE: differing_entries=4969134 entries_above_1e-3=485052 max_residual=0.03125 rows_below_32={'differing_entries': 153872, 'differing_rows': 31, 'entries_above_1e-3': 113448, 'max_residual': 0.03125} rows_32_plus={'differing_entries': 4815262, 'differing_rows': 946, 'entries_above_1e-3': 371604, 'max_residual': 0.0086669921875} read=UNIFORM_ROUNDING_REASSOCIATION.
ROUTE_COUNTERS: {"0": {"flag_value": "0", "layout_line_count": 1, "occupancy_line_count": 1, "rescale_batch_line_count": 1, "route_counters": {"cache_peak": {"after": 0, "before": 0, "delta": 0}, "cap": {"after": 0, "before": 0, "delta": 0}, "effective_cap": {"after": 0, "before": 0, "delta": 0}, "evictions": {"after": 0, "before": 0, "delta": 0}, "hits": {"after": 0, "before": 0, "delta": 0}, "inserts": {"after": 0, "before": 0, "delta": 0}}, "sweep_arm_line_count": 1}, "1": {"flag_value": "1", "layout_line_count": 1, "occupancy_line_count": 1, "rescale_batch_line_count": 1, "route_counters": {"cache_peak": {"after": 0, "before": 0, "delta": 0}, "cap": {"after": 0, "before": 0, "delta": 0}, "effective_cap": {"after": 0, "before": 0, "delta": 0}, "evictions": {"after": 0, "before": 0, "delta": 0}, "hits": {"after": 0, "before": 0, "delta": 0}, "inserts": {"after": 0, "before": 0, "delta": 0}}, "sweep_arm_line_count": 1}}
OCCUPANCY:
[rescale-batch] retile=0 D=256 tile_floats=320 kv_sh_bytes=16384 requested_batch=4 kv_only_max_batch=6 chosen_batch=4 staging_bytes=10240 rounds=4 q_region_bytes=32768 smem_bytes=32768
[wmma-layout] dynamic_smem=32768 local_shared_bytes=32768 per_workgroup_scratch_bytes=16384 global_scratch_bytes=6291456 state_lds_bytes=0 retile_flag=MLX_ROCM_RETILE_ATTENTION retile_value=0
[wmma-layout] blocks_per_CU=2 source=hipOccupancyMaxActiveBlocksPerMultiprocessor dynamic_smem=32768 registers=244 shared_size_bytes=0
[rescale-batch] retile=1 D=256 tile_floats=320 kv_sh_bytes=4352 requested_batch=4 kv_only_max_batch=1 chosen_batch=4 staging_bytes=10240 rounds=4 q_region_bytes=17408 smem_bytes=27648
[wmma-layout] dynamic_smem=27648 local_shared_bytes=27648 per_workgroup_scratch_bytes=4608 global_scratch_bytes=3428352 state_lds_bytes=0 retile_flag=MLX_ROCM_RETILE_ATTENTION retile_value=1
[wmma-layout] blocks_per_CU=2 source=hipOccupancyMaxActiveBlocksPerMultiprocessor dynamic_smem=27648 registers=125 shared_size_bytes=0
PRE_REGISTERED_READ: SECOND_BUILT_NEGATIVE_MEMBER_PARKED; built_negative=true; family_status=PARKED-OPEN.
RULING_CORRECTION: first_difference_row=1; row_gated=false; wider_head_defect_scale_approx=16; member_status=PARKED-OPEN.
UNBUILT_MEMBERS: float32-P staging build; GPU re-tile that reproduces shipped summation order.
SCOPE: build=false product_change=NONE vllm=UNTOUCHED pr=NONE merge=NONE.
