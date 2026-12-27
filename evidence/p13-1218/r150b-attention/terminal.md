# R150B attention partition terminal

STATUS: IN_KERNEL_PHASE_ROUTE_RETIRED; PARTITION_PUBLISHED=false; BUILD=true; PRODUCT_CHANGE=PROBE_ONLY.
PROVENANCE wheel_md5=79cca85acd41e3d489c059055713714f source_head=44a081276153432ed9e6d562363318114b9f998f profiler_md5=132cb6a860aa84f0457251da97f6aa73 prompt_sha256=959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da
ARM shipped: valid=true complete=true steady_n=9 wheel_md5=79cca85acd41e3d489c059055713714f
TRACE_CLASS arm=shipped class=matrix kernel_ms_per_pass=87.87049099999992 launches_per_pass=383 wall_ms_per_pass=187.17391300015152
TRACE_CLASS arm=shipped class=attention kernel_ms_per_pass=69.14292200000004 launches_per_pass=97 wall_ms_per_pass=187.17391300015152
TRACE_CLASS arm=shipped class=other kernel_ms_per_pass=16.162721 launches_per_pass=1470 wall_ms_per_pass=187.17391300015152
TRACE_CLASS arm=shipped class=total kernel_ms_per_pass=173.17613399999996 launches_per_pass=1950 wall_ms_per_pass=187.17391300015152
PHASE arm=shipped stage=score_multiply cycles_per_pass=56815892.625 launch_count_per_pass=31 phase_indices=[1]
PHASE arm=shipped stage=softmax_plus_rescale cycles_per_pass=44579568.0625 launch_count_per_pass=31 phase_indices=[3, 4]
PHASE arm=shipped stage=output_multiply cycles_per_pass=3212700.539061 launch_count_per_pass=31 phase_indices=[7]
COVERAGE arm=shipped ratio=0.9282772412400315 per_rep_min=0.9236561267888748 per_rep_max=0.9407197029708321 band=0.85-1.0 status=PASS
ROUTE_COUNTERS arm=shipped rep=1 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=shipped rep=2 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=shipped rep=3 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=shipped rep=4 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=shipped rep=5 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=shipped rep=6 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=shipped rep=7 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=shipped rep=8 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=shipped rep=9 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
PHASE_QUALITY arm=shipped rep=1 groups=31 mixed_groups=31 mixed_phases=[1, 2, 9] wmma_launches=31
PHASE_QUALITY arm=shipped rep=2 groups=31 mixed_groups=31 mixed_phases=[1, 2, 9] wmma_launches=31
PHASE_QUALITY arm=shipped rep=3 groups=31 mixed_groups=31 mixed_phases=[1, 2, 9] wmma_launches=31
PHASE_QUALITY arm=shipped rep=4 groups=31 mixed_groups=31 mixed_phases=[1, 2, 9] wmma_launches=31
PHASE_QUALITY arm=shipped rep=5 groups=31 mixed_groups=30 mixed_phases=[1, 2, 9] wmma_launches=31
PHASE_QUALITY arm=shipped rep=6 groups=31 mixed_groups=31 mixed_phases=[1, 2, 9] wmma_launches=31
PHASE_QUALITY arm=shipped rep=7 groups=31 mixed_groups=31 mixed_phases=[1, 2, 9] wmma_launches=31
PHASE_QUALITY arm=shipped rep=8 groups=31 mixed_groups=30 mixed_phases=[1, 2, 9] wmma_launches=31
PHASE_QUALITY arm=shipped rep=9 groups=31 mixed_groups=30 mixed_phases=[1, 2, 9] wmma_launches=31
ARM candidate: valid=true complete=true steady_n=9 wheel_md5=79cca85acd41e3d489c059055713714f
TRACE_CLASS arm=candidate class=matrix kernel_ms_per_pass=87.56851300000014 launches_per_pass=383 wall_ms_per_pass=195.6190129276365
TRACE_CLASS arm=candidate class=attention kernel_ms_per_pass=77.502139 launches_per_pass=97 wall_ms_per_pass=195.6190129276365
TRACE_CLASS arm=candidate class=other kernel_ms_per_pass=16.118999000000024 launches_per_pass=1471 wall_ms_per_pass=195.6190129276365
TRACE_CLASS arm=candidate class=total kernel_ms_per_pass=181.47660799999989 launches_per_pass=1951 wall_ms_per_pass=195.6190129276365
PHASE arm=candidate stage=score_multiply cycles_per_pass=25304830.8125 launch_count_per_pass=31 phase_indices=[1]
PHASE arm=candidate stage=softmax_plus_rescale cycles_per_pass=29602864.546875 launch_count_per_pass=31 phase_indices=[3, 4]
PHASE arm=candidate stage=output_multiply cycles_per_pass=2623368.128906 launch_count_per_pass=31 phase_indices=[7]
COVERAGE arm=candidate ratio=0.9311861250647734 per_rep_min=0.9225110937477948 per_rep_max=0.9439696131768481 band=0.85-1.0 status=PASS
ROUTE_COUNTERS arm=candidate rep=1 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=candidate rep=2 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=candidate rep=3 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=candidate rep=4 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=candidate rep=5 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=candidate rep=6 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=candidate rep=7 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=candidate rep=8 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=candidate rep=9 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
PHASE_QUALITY arm=candidate rep=1 groups=31 mixed_groups=22 mixed_phases=[1, 2, 9] wmma_launches=31
PHASE_QUALITY arm=candidate rep=2 groups=31 mixed_groups=24 mixed_phases=[1, 2, 9] wmma_launches=31
PHASE_QUALITY arm=candidate rep=3 groups=31 mixed_groups=25 mixed_phases=[2, 9] wmma_launches=31
PHASE_QUALITY arm=candidate rep=4 groups=31 mixed_groups=25 mixed_phases=[1, 2, 9] wmma_launches=31
PHASE_QUALITY arm=candidate rep=5 groups=31 mixed_groups=25 mixed_phases=[2, 9] wmma_launches=31
PHASE_QUALITY arm=candidate rep=6 groups=31 mixed_groups=24 mixed_phases=[2, 9] wmma_launches=31
PHASE_QUALITY arm=candidate rep=7 groups=31 mixed_groups=24 mixed_phases=[1, 2, 9] wmma_launches=31
PHASE_QUALITY arm=candidate rep=8 groups=31 mixed_groups=22 mixed_phases=[2, 9] wmma_launches=31
PHASE_QUALITY arm=candidate rep=9 groups=31 mixed_groups=25 mixed_phases=[1, 2, 9] wmma_launches=31
CONTAMINATION label=CONTAMINATED_FOR_CLASS_PRICING threshold_movement_ratio=0.03
UNTOUCHED kernel=void mlx::core::rocm::affine_dequantize_packed_kernel<hip_bfloat16, 8>(unsigned char const*, hip_bfloat16 const*, hip_bfloat16 const*, hip_bfloat16*, unsigned long, int) class=other grid=3072 1 1 control_ms_per_pass=0.00416 candidate_ms_per_pass=0.00448 duration_ratio=1.0769230769230769 movement_ratio=0.07692307692307687 contaminated=true
UNTOUCHED kernel=void mlx::core::rocm::binary_vs<mlx::core::rocm::Subtract, float, float, unsigned int, 4>(float const*, float const*, float*, unsigned int) class=other grid=50176 1 1 control_ms_per_pass=0.0072 candidate_ms_per_pass=0.0061200000000000004 duration_ratio=0.8500000000000001 movement_ratio=0.1499999999999999 contaminated=true
UNTOUCHED kernel=void mlx::core::rocm::copy_s<hip_bfloat16, hip_bfloat16, unsigned int, 4>(hip_bfloat16 const*, hip_bfloat16*, unsigned int) class=other grid=262144 1 1 control_ms_per_pass=0.25080199999999997 candidate_ms_per_pass=0.237361 duration_ratio=0.9464079233817912 movement_ratio=0.05359207661820875 contaminated=true
UNTOUCHED kernel=void mlx::core::rocm::copy_v<hip_bfloat16, hip_bfloat16, unsigned int, 4>(hip_bfloat16 const*, hip_bfloat16*, unsigned int) class=other grid=262144 1 1 control_ms_per_pass=0.467924 candidate_ms_per_pass=0.4956830000000001 duration_ratio=1.0593237363332508 movement_ratio=0.05932373633325083 contaminated=true
UNTOUCHED kernel=void mlx::core::rocm::gather_rows_kernel<hip_bfloat16, int>(hip_bfloat16 const*, int const*, hip_bfloat16*, long, unsigned int, int) class=other grid=250112 1 1 control_ms_per_pass=0.00816 candidate_ms_per_pass=0.00848 duration_ratio=1.0392156862745097 movement_ratio=0.039215686274509665 contaminated=true
UNTOUCHED kernel=void mlx::core::rocm::gather_rows_kernel<hip_bfloat16, int>(hip_bfloat16 const*, int const*, hip_bfloat16*, long, unsigned int, int) class=other grid=256 1 1 control_ms_per_pass=0.01832 candidate_ms_per_pass=0.010839999999999999 duration_ratio=0.5917030567685589 movement_ratio=0.40829694323144106 contaminated=true
UNTOUCHED kernel=void mlx::core::rocm::gather_rows_kernel<unsigned int, int>(unsigned int const*, int const*, unsigned int*, long, unsigned int, int) class=other grid=250112 1 1 control_ms_per_pass=0.00652 candidate_ms_per_pass=0.00632 duration_ratio=0.9693251533742332 movement_ratio=0.030674846625766805 contaminated=true
UNTOUCHED_KERNEL_ROWS=34 CONTAMINATED_ROWS=7
PRE_REGISTERED_READ {"admissible": false, "candidate_build_funded": false, "evaluation_arm": "candidate", "instrument_finding": true, "multiplies_share": 0.2784972181468875, "read_a": {"candidate_route": "packed-read", "combined_absolute_gap_ms": 46.2, "met": false, "threshold": 0.6}, "read_b": {"approximate_deviation_ms": 0.002, "approximate_speed_context_ms": 11, "met": false, "target": "rescale staging", "threshold": 0.35}, "read_c": {"coverage_gate": "PASS", "instrument_finding": true, "replacement": "sampled in-model timer build", "tool_supported": true}, "reason": "STAGE_RECONCILIATION_OUTSIDE_0.90-1.10", "replacement": "sampled in-model timer build", "retarget_owner": "cloudy", "softmax_rescale_share": 0.2951968167650399}
SCOPE build=true product_change=PROBE_ONLY candidate_build=NONE vllm=UNTOUCHED pr=NONE merge=NONE.

ATTEMPT=2; SESSION_RC=0; START_ISO=2026-12-21T02:48:26Z; DONE_ISO=2026-12-21T02:48:39Z; ELAPSED_S=13; FAILED=0
RECONCILIATION arm=shipped counted_phase_cycles=104608161.226561 class_kernel_wall_ms=69.14292200000004 counted_stage_ms=44.51603257140294 ratio=0.6438263134352771 band=0.90-1.10 status=FAIL probe_overhead_vs_r141_ms=33.96443000000003 control_attention_ms=35.17849200000001 wheel_md5=79cca85acd41e3d489c059055713714f
RECONCILIATION arm=candidate counted_phase_cycles=57531063.488281 class_kernel_wall_ms=77.502139 counted_stage_ms=44.485977734605385 ratio=0.5739967736194401 band=0.90-1.10 status=FAIL probe_overhead_vs_r141_ms=42.32364699999999 control_attention_ms=35.17849200000001 wheel_md5=79cca85acd41e3d489c059055713714f
FINAL STATUS=IN_KERNEL_PHASE_ROUTE_RETIRED; REASON=STAGE_RECONCILIATION_OUTSIDE_0.90-1.10; REPLACEMENT=sampled in-model timer build; THIRD_ATTEMPT=NONE; CANDIDATE_BUILD=NONE
