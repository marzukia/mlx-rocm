# R149 attention partition terminal

STATUS: PARTITION; PARTITION_PUBLISHED=true; BUILD=false; PRODUCT_CHANGE=NONE.
PROVENANCE wheel_md5=5fb3dee0c7682c98bb443c9a7b23d135 source_head=89b39a4b1fb1fa91523c153d5bbca00fe922ff36 profiler_md5=132cb6a860aa84f0457251da97f6aa73 prompt_sha256=959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da
ARM shipped: valid=true complete=true steady_n=9 wheel_md5=5fb3dee0c7682c98bb443c9a7b23d135
TRACE_CLASS arm=shipped class=matrix kernel_ms_per_pass=87.76045100000005 launches_per_pass=383 wall_ms_per_pass=177.0938860718161
TRACE_CLASS arm=shipped class=attention kernel_ms_per_pass=59.249523000000025 launches_per_pass=97 wall_ms_per_pass=177.0938860718161
TRACE_CLASS arm=shipped class=other kernel_ms_per_pass=16.26222299999999 launches_per_pass=1471 wall_ms_per_pass=177.0938860718161
TRACE_CLASS arm=shipped class=total kernel_ms_per_pass=162.91723599999995 launches_per_pass=1951 wall_ms_per_pass=177.0938860718161
PHASE arm=shipped stage=score_multiply cycles_per_pass=37467992.75 launch_count_per_pass=31 phase_indices=[1]
PHASE arm=shipped stage=softmax_plus_rescale cycles_per_pass=26545111.078125 launch_count_per_pass=31 phase_indices=[3, 4]
PHASE arm=shipped stage=output_multiply cycles_per_pass=168121.146973 launch_count_per_pass=31 phase_indices=[7]
COVERAGE arm=shipped ratio=0.9236985851411582 per_rep_min=0.9198996237075625 per_rep_max=0.9387029745600189 band=0.85-1.0 status=PASS
ROUTE_COUNTERS arm=shipped rep=1 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=shipped rep=2 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=shipped rep=3 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=shipped rep=4 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=shipped rep=5 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=shipped rep=6 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=shipped rep=7 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=shipped rep=8 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=shipped rep=9 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
PHASE_QUALITY arm=shipped rep=1 groups=31 mixed_groups=4 mixed_phases=[9] wmma_launches=31
PHASE_QUALITY arm=shipped rep=2 groups=31 mixed_groups=2 mixed_phases=[9] wmma_launches=31
PHASE_QUALITY arm=shipped rep=3 groups=31 mixed_groups=1 mixed_phases=[9] wmma_launches=31
PHASE_QUALITY arm=shipped rep=4 groups=31 mixed_groups=1 mixed_phases=[9] wmma_launches=31
PHASE_QUALITY arm=shipped rep=5 groups=31 mixed_groups=1 mixed_phases=[9] wmma_launches=31
PHASE_QUALITY arm=shipped rep=6 groups=31 mixed_groups=2 mixed_phases=[9] wmma_launches=31
PHASE_QUALITY arm=shipped rep=7 groups=31 mixed_groups=1 mixed_phases=[9] wmma_launches=31
PHASE_QUALITY arm=shipped rep=8 groups=31 mixed_groups=2 mixed_phases=[9] wmma_launches=31
PHASE_QUALITY arm=shipped rep=9 groups=31 mixed_groups=0 mixed_phases=[] wmma_launches=31
ARM candidate: valid=true complete=true steady_n=9 wheel_md5=5fb3dee0c7682c98bb443c9a7b23d135
TRACE_CLASS arm=candidate class=matrix kernel_ms_per_pass=87.26142199999992 launches_per_pass=383 wall_ms_per_pass=181.1827279161662
TRACE_CLASS arm=candidate class=attention kernel_ms_per_pass=63.56547600000003 launches_per_pass=97 wall_ms_per_pass=181.1827279161662
TRACE_CLASS arm=candidate class=other kernel_ms_per_pass=16.195709000000033 launches_per_pass=1471 wall_ms_per_pass=181.1827279161662
TRACE_CLASS arm=candidate class=total kernel_ms_per_pass=167.022607 launches_per_pass=1951 wall_ms_per_pass=181.1827279161662
PHASE arm=candidate stage=score_multiply cycles_per_pass=17942972.03125 launch_count_per_pass=31 phase_indices=[1]
PHASE arm=candidate stage=softmax_plus_rescale cycles_per_pass=26835798.796875 launch_count_per_pass=31 phase_indices=[3, 4]
PHASE arm=candidate stage=output_multiply cycles_per_pass=248465.126463 launch_count_per_pass=31 phase_indices=[7]
COVERAGE arm=candidate ratio=0.9252281510086564 per_rep_min=0.9174066219619452 per_rep_max=0.9382891521521802 band=0.85-1.0 status=PASS
ROUTE_COUNTERS arm=candidate rep=1 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=candidate rep=2 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=candidate rep=3 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=candidate rep=4 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=candidate rep=5 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=candidate rep=6 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=candidate rep=7 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=candidate rep=8 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=candidate rep=9 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
PHASE_QUALITY arm=candidate rep=1 groups=31 mixed_groups=0 mixed_phases=[] wmma_launches=31
PHASE_QUALITY arm=candidate rep=2 groups=31 mixed_groups=0 mixed_phases=[] wmma_launches=31
PHASE_QUALITY arm=candidate rep=3 groups=31 mixed_groups=0 mixed_phases=[] wmma_launches=31
PHASE_QUALITY arm=candidate rep=4 groups=31 mixed_groups=0 mixed_phases=[] wmma_launches=31
PHASE_QUALITY arm=candidate rep=5 groups=31 mixed_groups=0 mixed_phases=[] wmma_launches=31
PHASE_QUALITY arm=candidate rep=6 groups=31 mixed_groups=0 mixed_phases=[] wmma_launches=31
PHASE_QUALITY arm=candidate rep=7 groups=31 mixed_groups=0 mixed_phases=[] wmma_launches=31
PHASE_QUALITY arm=candidate rep=8 groups=31 mixed_groups=0 mixed_phases=[] wmma_launches=31
PHASE_QUALITY arm=candidate rep=9 groups=31 mixed_groups=0 mixed_phases=[] wmma_launches=31
CONTAMINATION label=CONTAMINATED_FOR_CLASS_PRICING threshold_movement_ratio=0.03
UNTOUCHED kernel=void mlx::core::rocm::gather_rows_kernel<hip_bfloat16, int>(hip_bfloat16 const*, int const*, hip_bfloat16*, long, unsigned int, int) class=other grid=250112 1 1 control_ms_per_pass=0.00884 candidate_ms_per_pass=0.0084 duration_ratio=0.9502262443438912 movement_ratio=0.049773755656108754 contaminated=true
UNTOUCHED kernel=void mlx::core::rocm::rope_freqs<hip_bfloat16, false, true>(hip_bfloat16 const*, hip_bfloat16*, int const*, float const*, float, float, mlx::core::rocm::hip_array<long, 3>, mlx::core::rocm::hip_array<long, 3>, long, int, HIP_vector_type<unsigned int, 3u>, long) class=other grid=48 992 6 control_ms_per_pass=0.35072200000000003 candidate_ms_per_pass=0.3618819999999999 duration_ratio=1.0318200740187382 movement_ratio=0.03182007401873821 contaminated=true
UNTOUCHED_KERNEL_ROWS=34 CONTAMINATED_ROWS=2
PRE_REGISTERED_READ {"candidate_build_funded": false, "evaluation_arm": "candidate", "multiplies_share": 0.25282214740530373, "read_a": {"candidate_route": "packed-read", "combined_absolute_gap_ms": 46.2, "met": false, "threshold": 0.6}, "read_b": {"approximate_deviation_ms": 0.002, "approximate_speed_context_ms": 11, "met": true, "target": "rescale staging", "threshold": 0.35}, "read_c": {"coverage_gate": "PASS", "instrument_finding": false, "replacement": "sampled in-model timer build", "tool_supported": true}, "retarget_owner": "cloudy", "softmax_rescale_share": 0.3729603230542981}
SCOPE build=false product_change=NONE vllm=UNTOUCHED pr=NONE merge=NONE.
