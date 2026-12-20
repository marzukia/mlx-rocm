OPEN: R115 phase timer ordered
# R112 outside-kernel price page

STATUS: CLOSED_MEASURED_NEGATIVE; REGION_MISMATCH_CORRECTED. The outside-kernel family is CLOSED on the R115 measurement. The attention family remains open for R120/R121. No build was started for this page.

SAME-ARM BASIS: the root session control has an unprofiled steady median of 151.48340887390077 ms over nine non-cold reps. Its banked clean kernel-time sum is 115.47081644444445 ms/pass over nine steady prefill passes. Divisor=9, boundary=largest inter-kernel gap, prefill rows=666, matrix launches=125; cold records and decode rows are excluded.

MIXED-MODE REMAINDER: unprofiled wall 151.48340887390077 minus profiled clean kernel-time sum 115.47081644444445 gives 36.01259242945632 ms/pass. The two terms have different modes and the subtraction is labelled accordingly.

SAME-HARNESS REMAINDER: profiled wall 158.98543200455606 minus the same profiled clean kernel-time sum 115.47081644444445 gives 43.51461556011161 ms/pass. Both terms are profiled; this is the same-harness version ordered by Cloudy.

R102 CONTEXT, NOT THE ADJUDICATION BASIS: the shipped-wheel unprofiled median is 151.13775001373142 ms. Subtracting the same banked kernel-time sum gives 35.66693356928697 ms/pass, but this is a cross-session context calculation. R101's 25.206519 ms/pass figure is a mixed reference/session gap and is retired from the op line.

BUCKET TABLE:
- outside_kernel_total: MEASURED_ARITHMETIC, with separate mixed-mode and same-harness values above; this is not a named bucket measurement.
- launch_gaps: UNMEASURED; kernel timestamps do not provide a host-phase timer.
- host_dispatch: UNMEASURED; no separate host dispatch duration is banked.
- sync_points: UNMEASURED; no separate sync duration is banked.
- allocator_cache_work: UNMEASURED; counter and byte fields are present, but their durations are absent.
- unassigned_remainder: UNMEASURED; no named bucket is allowed to absorb the total by remainder.

TOP CANDIDATE SITE 1: `harness/run.py:252-258` contains `identity_run` and the `generate_step` call for token derivation and first-decode enqueue/sync. Cost status is UNMEASURED. Cheapest test is the R115 unprofiled phase-timer control on the unchanged shipped wheel with the same prompt and no profiler, at most two card minutes. The bar derived from the measured 151.137750 ms baseline is wall at or below 145.137750 ms for a 6 ms saving, and at or below 127.223153 ms for the full 23.914597 ms requirement.

TOP CANDIDATE SITE 2: `evidence/p13-1218/r87-attempt1/r70_probe.py:328-380` contains the per-rep snapshot and wall instrumentation, with the snapshot definition at `:164`. Cost status is UNMEASURED for allocator and cache bookkeeping. Cheapest test is the same phase-timer control with allocator and cache snapshot phases timed separately, at most two card minutes. The bar is again wall at or below 145.137750 ms for a 6 ms saving and at or below 127.223153 ms for the full requirement.

DISCRIMINATING PREDICTION: if either named site prices at least 6 ms, the unchanged-wheel phase-timer control will show identical token and logits digests and a total wall at or below 145.137750 ms. If both named phase timings sum to less than 6 ms or the wall remains above that line, neither bucket justifies a build.

BUILD COUNT AND CARD MINUTES: this page has BUILD_COUNT=0 and CARD_MINUTES=0. R115 is ordered as a no-build phase-timer control with a two-card-minute budget.

R112-RECORD-CORRECTION failed=0 card_minutes=0

R115 MEASURED ADDENDUM: the attempt5 flag-off timer completed with rc=0 and nine steady reps. Median prompt_build_ms=114.904198, first_decode_enqueue_ms=1.880138, first_token_sync_ms=13.949748, allocator_cache_snapshot_ms=0.007865. The same-wheel identity capture and the profiler trace gap are preserved in evidence/p13-1218/r116-retile/. Untouched-class ratios remain UNAVAILABLE_NO_PROFILER_TRACES.

R115 PHASE-BOUNDARY READ: r115_probe.py:279-296 prompt_build_ms includes mx.eval over prompt-cache states and is a device-wide completion wait. Lines 298-305 first_decode_enqueue_ms are host enqueue only. Lines 307-310 first_token_sync_ms include mx.eval(y), the first decode step GPU work. Lines 186-188 allocator_cache_snapshot_ms time the counter around the snapshot call.
R115 PARTITION: arm wall median=130.740446 ms; phase medians 114.904198 + 1.880138 + 13.949748 + 0.007865 = 130.741949 ms, closing to 0.0015 ms. Stream=3cb65cad26f0a517 and first token=976, the shipped class.
R112 CLOSURE: the 36.01259242945632 and 43.51461556011161 figures are RETIRED with label REGION_MISMATCH. A prefill-only kernel sum was subtracted from a wall that also generates eight tokens. The real host-side non-GPU share is about 1.89 ms. The remaining generated-token and digest work is GPU work, not a 36-44 ms host pool.
