R173-START iso=2026-12-22T10:10:53Z
STATUS=INSTRUMENT_FINDING
PARTITION_PUBLISHED=false
DECODE=FROZEN BUILD=NOT_RUN LABEL=CANDIDATE_DENOMINATOR_NOT_YET_GRADED
PROFILER path=<GUEST_MODELS>/radiance-host-opt-093/rocm/core-7.14/bin/rocprofv3 md5=132cb6a860aa84f0457251da97f6aa73 support_banner=true unsupported_device=false
TRACE csv_count=1 kernel_dispatch_rows=12855
ANCHOR_SANITY status=PASS prompt_n=978 tok_s=9592.937714565964 expected_tok_s=9609.1 tolerance=0.05
COVERAGE pooled=0.9264393988133685 per_rep_min=0.893806275574812 per_rep_max=0.9331981912089394 band=0.85-1.00
FAMILY family=tensile_gemm reference_share=0.0 ours_share=0.4909861958401383 share_ratio=0.0 reference_median_ms=0.0 ours_median_ms=69.03296200000001 above_ours=false
FAMILY family=mlx_quantised_path reference_share=0.7033453317903188 ours_share=0.09409334454368942 share_ratio=7.4749742949538955 reference_median_ms=60.93309500000001 ours_median_ms=13.089162000000007 above_ours=true
FAMILY family=dense_matvec reference_share=0.014705940453240633 ours_share=0.056656485752461176 share_ratio=0.25956323019208444 reference_median_ms=1.270847 ours_median_ms=7.6992899999999995 above_ours=false
FAMILY family=attention reference_share=0.1088704814863232 ours_share=0.2482806945912191 share_ratio=0.43849757092702124 reference_median_ms=9.433536999999998 ours_median_ms=34.87198599999996 above_ours=false
FAMILY family=staging reference_share=0.03361278305095901 ours_share=0.054331420557108975 share_ratio=0.6186619585186045 reference_median_ms=2.9078969999999997 ours_median_ms=7.6494909999999905 above_ours=false
FAMILY family=other reference_share=0.13946546321915834 ours_share=0.05565185871538294 share_ratio=2.506034235665307 reference_median_ms=12.112350999999995 ours_median_ms=7.38736900000001 above_ours=true
READ_A status=NOT_FIRED detail={"attention_share_ratio": 0.43849757092702124, "interpretation": "not selected", "name": "reference attention share at or near ours", "near_rule": "0.75 <= reference_share / ours_share <= 1.25", "status": "NOT_FIRED"}
READ_B status=FIRED detail={"attention_share_ratio": 0.43849757092702124, "far_below_rule": "reference_share / ours_share < 0.75", "interpretation": "attention gets the first structural candidate", "name": "reference attention far below ours", "status": "FIRED"}
READ_C status=FIRED detail={"different_fields": {"mlx_quantised_path": ["family_share", "kernel_ms_per_pass", "launches_per_pass", "wall_ms_per_pass", "coverage_ratio", "kernel_name", "grid_shape"], "other": ["family_share", "kernel_ms_per_pass", "launches_per_pass", "wall_ms_per_pass", "coverage_ratio", "kernel_name", "grid_shape"]}, "families": ["mlx_quantised_path", "other"], "interpretation": "instrument finding; no win claim", "name": "any reference family share above 100 percent of ours", "status": "FIRED"}
INSTRUMENT_FINDING families=["mlx_quantised_path", "other"] different_fields={"mlx_quantised_path": ["family_share", "kernel_ms_per_pass", "launches_per_pass", "wall_ms_per_pass", "coverage_ratio", "kernel_name", "grid_shape"], "other": ["family_share", "kernel_ms_per_pass", "launches_per_pass", "wall_ms_per_pass", "coverage_ratio", "kernel_name", "grid_shape"]}
ERRORS: []
NO_PERCENTAGE_AGAINST_ANCHOR=true; no build, PR, merge, or vLLM change is published.
ZERO_ROW_TEST status=PASS named_reason=PROFILER_ZERO_ROWS
R173-DONE iso=2026-12-22T10:11:11Z elapsed_s=18 rc=2
