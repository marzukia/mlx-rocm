# R150 attention partition terminal

STATUS: IN_KERNEL_PHASE_ROUTE_RETIRED; PARTITION_PUBLISHED=false; BUILD=true; PRODUCT_CHANGE=PROBE_ONLY.
PROVENANCE wheel_md5=06f58acae18cca57d06179237d837f7a source_head=0eed94f7c1d65d5d397b2c2105a4e76f527c97d8 profiler_md5=132cb6a860aa84f0457251da97f6aa73 prompt_sha256=959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da
ARM shipped: valid=true complete=true steady_n=9 wheel_md5=06f58acae18cca57d06179237d837f7a
TRACE_CLASS arm=shipped class=matrix kernel_ms_per_pass=87.36936199999995 launches_per_pass=383 wall_ms_per_pass=180.17076305113733
TRACE_CLASS arm=shipped class=attention kernel_ms_per_pass=62.812704999999994 launches_per_pass=97 wall_ms_per_pass=180.17076305113733
TRACE_CLASS arm=shipped class=other kernel_ms_per_pass=16.217266000000013 launches_per_pass=1472 wall_ms_per_pass=180.17076305113733
TRACE_CLASS arm=shipped class=total kernel_ms_per_pass=166.274135 launches_per_pass=1952 wall_ms_per_pass=180.17076305113733
PHASE arm=shipped stage=score_multiply cycles_per_pass=43112392.375 launch_count_per_pass=31 phase_indices=[1]
PHASE arm=shipped stage=softmax_plus_rescale cycles_per_pass=31498410.09375 launch_count_per_pass=31 phase_indices=[3, 4]
PHASE arm=shipped stage=output_multiply cycles_per_pass=556880.134768 launch_count_per_pass=31 phase_indices=[7]
COVERAGE arm=shipped ratio=0.9086732239090716 per_rep_min=0.8034827897445473 per_rep_max=0.9398866352838718 band=0.85-1.0 status=FAIL
ROUTE_COUNTERS arm=shipped rep=1 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=shipped rep=2 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=shipped rep=3 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=shipped rep=4 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=shipped rep=5 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=shipped rep=6 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=shipped rep=7 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=shipped rep=8 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
ROUTE_COUNTERS arm=shipped rep=9 {"cache_peak": 6272581632, "cap": 3141009408, "effective_cap": 6272581632, "evictions": 0, "hits": 125, "inserts": 0, "resident_bytes": 6272581632, "resident_entries": 125}
PHASE_QUALITY arm=shipped rep=1 groups=31 mixed_groups=1 mixed_phases=[9] wmma_launches=31
PHASE_QUALITY arm=shipped rep=2 groups=31 mixed_groups=2 mixed_phases=[9] wmma_launches=31
PHASE_QUALITY arm=shipped rep=3 groups=31 mixed_groups=3 mixed_phases=[9] wmma_launches=31
PHASE_QUALITY arm=shipped rep=4 groups=31 mixed_groups=0 mixed_phases=[] wmma_launches=31
PHASE_QUALITY arm=shipped rep=5 groups=31 mixed_groups=2 mixed_phases=[9] wmma_launches=31
PHASE_QUALITY arm=shipped rep=6 groups=31 mixed_groups=1 mixed_phases=[9] wmma_launches=31
PHASE_QUALITY arm=shipped rep=7 groups=31 mixed_groups=2 mixed_phases=[9] wmma_launches=31
PHASE_QUALITY arm=shipped rep=8 groups=31 mixed_groups=2 mixed_phases=[9] wmma_launches=31
PHASE_QUALITY arm=shipped rep=9 groups=31 mixed_groups=3 mixed_phases=[9] wmma_launches=31
ARM candidate: valid=true complete=true steady_n=9 wheel_md5=06f58acae18cca57d06179237d837f7a
TRACE_CLASS arm=candidate class=matrix kernel_ms_per_pass=87.30645999999997 launches_per_pass=383 wall_ms_per_pass=184.81586896814406
TRACE_CLASS arm=candidate class=attention kernel_ms_per_pass=67.08150199999999 launches_per_pass=97 wall_ms_per_pass=184.81586896814406
TRACE_CLASS arm=candidate class=other kernel_ms_per_pass=16.177314000000045 launches_per_pass=1472 wall_ms_per_pass=184.81586896814406
TRACE_CLASS arm=candidate class=total kernel_ms_per_pass=170.565276 launches_per_pass=1952 wall_ms_per_pass=184.81586896814406
PHASE arm=candidate stage=score_multiply cycles_per_pass=19070926.0 launch_count_per_pass=31 phase_indices=[1]
PHASE arm=candidate stage=softmax_plus_rescale cycles_per_pass=27040809.234375 launch_count_per_pass=31 phase_indices=[3, 4]
PHASE arm=candidate stage=output_multiply cycles_per_pass=600013.765626 launch_count_per_pass=31 phase_indices=[7]
COVERAGE arm=candidate ratio=0.9272313425803069 per_rep_min=0.9214419143259107 per_rep_max=0.9395837503827674 band=0.85-1.0 status=PASS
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
CONTAMINATION label=CLEAN_FOR_CLASS_PRICING threshold_movement_ratio=0.03
UNTOUCHED_KERNEL_ROWS=0 CONTAMINATED_ROWS=0
PRE_REGISTERED_READ {"admissible": false, "candidate_build_funded": false, "evaluation_arm": "candidate", "instrument_finding": true, "multiplies_share": 0.26169026334189716, "read_a": {"candidate_route": "packed-read", "combined_absolute_gap_ms": 46.2, "met": false, "threshold": 0.6}, "read_b": {"approximate_deviation_ms": 0.002, "approximate_speed_context_ms": 11, "met": true, "target": "rescale staging", "threshold": 0.35}, "read_c": {"coverage_gate": "PASS", "instrument_finding": true, "replacement": "sampled in-model timer build", "tool_supported": true}, "reason": "STAGE_RECONCILIATION_OUTSIDE_0.90-1.10", "replacement": "sampled in-model timer build", "retarget_owner": "cloudy", "softmax_rescale_share": 0.3597345410963595}
SCOPE build=true product_change=PROBE_ONLY candidate_build=NONE vllm=UNTOUCHED pr=NONE merge=NONE.

ATTEMPT=1; SESSION_RC=0; START_ISO=2026-12-21T02:45:51Z; DONE_ISO=2026-12-21T02:46:04Z; ELAPSED_S=13; FAILED=0
RECONCILIATION arm=shipped counted_phase_cycles=75167682.603518 class_kernel_wall_ms=62.812704999999994 counted_stage_ms=42.697400357272706 ratio=0.6797573891662955 band=0.90-1.10 status=FAIL probe_overhead_vs_r141_ms=27.63421299999998 control_attention_ms=35.17849200000001 wheel_md5=06f58acae18cca57d06179237d837f7a
RECONCILIATION arm=candidate counted_phase_cycles=46711749.000001 class_kernel_wall_ms=67.08150199999999 counted_stage_ms=41.07463410752027 ratio=0.6123093980143778 band=0.90-1.10 status=FAIL probe_overhead_vs_r141_ms=31.903009999999973 control_attention_ms=35.17849200000001 wheel_md5=06f58acae18cca57d06179237d837f7a
FINAL STATUS=IN_KERNEL_PHASE_ROUTE_RETIRED; REASON=STAGE_RECONCILIATION_OUTSIDE_0.90-1.10; REPLACEMENT=sampled in-model timer build; THIRD_ATTEMPT=NONE; CANDIDATE_BUILD=NONE
