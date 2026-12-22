R170-START iso=2026-12-22T10:02:03.920219Z
STATUS=BANKED_FOR_CLOUDY_REVIEW
CARD=NOT_RUN BUILD=NOT_RUN DECODE=FROZEN LABEL=CANDIDATE_DENOMINATOR_NOT_YET_GRADED
METHOD=harness rep windows; start_ns/end_ns=NANOSECONDS; cold rep 0 excluded
CIJK_ALIGNMENT decisions=1503 trace=1503 mismatches=0
VALIDATION tensile_gemm=69.032962ms/125 qmv_wide=13.053002ms/256 gemv=7.699290ms/2 sdpa_attention=34.619144ms/95
MARGIN_RANGE_MS=7.41-9.24
TOP_FAMILIES
CANDIDATE rank=1 family=tensile_gemm median_gpu_ms=69.03296200000001 median_launches=125 margin_coverage_lower=0.10734002692800576 margin_coverage_upper=0.13384910240415293 rate=88750647376974.16
CANDIDATE rank=2 family=attention median_gpu_ms=34.87198599999996 median_launches=97 margin_coverage_lower=0.21249148241800767 margin_coverage_upper=0.26496913597063304 rate=2312298853637.8745*kL
CANDIDATE rank=3 family=mlx_quantised_path median_gpu_ms=13.089162000000007 median_launches=259 margin_coverage_lower=0.5661172197272825 margin_coverage_upper=0.7059275452469758 rate=206431531210.58057*K
FULL_ROWS=KERNEL-PRICING.csv; FAMILY_ROWS=FAMILY-SUMMARY.csv; REP_WINDOWS=REP-WINDOWS.csv; no anchor percentage is published
