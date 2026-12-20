not worth it
# R112 outside-kernel price page

STATUS: ZERO_CARD_BENEFIT_UNPROVEN. No build, no card run, no PR merge, no decode, no answer-key change, no anchor change, and no vLLM change. The outside-kernel total is an arithmetic remainder, not a measurement of any named host bucket.

SAME-ARM BASIS: canonical R111 attempt3 control has an unprofiled steady median of 151.48340887390077 ms over nine non-cold reps. Its banked clean kernel-time sum is 115.47081644444445 ms/pass over nine steady prefill passes. The outside-kernel remainder is 151.48340887390077 - 115.47081644444445 = 36.01259242945632 ms/pass. Divisor=9, boundary=largest inter-kernel gap, prefill rows=666, matrix launches=125; cold records and decode rows are excluded.

R102 CONTEXT, NOT THE ADJUDICATION BASIS: the shipped-wheel unprofiled median is 151.13775001373142 ms. Subtracting the same banked kernel-time sum gives 35.66693356928697 ms/pass, but this is a cross-session context calculation. R101's 25.206519 ms/pass figure is a mixed reference/session gap and is not used as the same-arm measurement.

BUCKET TABLE:
- outside_kernel_total: MEASURED_ARITHMETIC, 36.01259242945632 ms/pass from the same-arm formula above; this is not a named bucket measurement.
- launch_gaps: UNMEASURED; kernel timestamps do not provide a host-phase timer.
- host_dispatch: UNMEASURED; no separate host dispatch duration is banked.
- sync_points: UNMEASURED; no separate sync duration is banked.
- allocator_cache_work: UNMEASURED; counter and byte fields are present, but their durations are absent.
- unassigned_remainder: UNMEASURED; no named bucket is allowed to absorb the total by remainder.

TOP CANDIDATE SITE 1: `harness/run.py:252-258` contains `identity_run` and the `generate_step` call for token derivation and first-decode enqueue/sync. Cost status is UNMEASURED. Cheapest test is one unprofiled one-rep phase-timer control on the unchanged shipped wheel with the same prompt and no profiler, at most two card minutes. The bar derived from the measured 151.137750 ms baseline is wall at or below 145.137750 ms for a 6 ms saving, and at or below 127.223153 ms for the full 23.914597 ms requirement.

TOP CANDIDATE SITE 2: `evidence/p13-1218/r87-attempt1/r70_probe.py:328-380` contains the per-rep snapshot and wall instrumentation, with the snapshot definition at `:164`. Cost status is UNMEASURED for allocator and cache bookkeeping. Cheapest test is the same phase-timer control with allocator and cache snapshot phases timed separately, at most two card minutes. The bar is again wall at or below 145.137750 ms for a 6 ms saving and at or below 127.223153 ms for the full requirement.

DISCRIMINATING PREDICTION: if either named site prices at least 6 ms, the unchanged-wheel phase-timer control will show identical token and logits digests and a total wall at or below 145.137750 ms. If both named phase timings sum to less than 6 ms or the wall remains above that line, neither bucket justifies a build.

BUILD COUNT AND CARD MINUTES: BUILD_COUNT=0 and CARD_MINUTES=0 for this page. The proposed phase-timer control is at most two card minutes and requires no build.

R112-SESSION-DONE failed=0 card_minutes=0
