STATUS: R129_STEP2_SWEEP_FAIL; SITE_FALSIFIED; STEP3_NOT_RUN; STEP4_NOT_RUN.
SOURCE_HEAD=8a1d3b77fa7adbf31b218972756ed2c8badb08d2; WHEEL_MD5=aaf76c2e868730b0cfd7882d262499b0.
BUILD_ELAPSED_S=181; BUILD_RC=0; SWEEP_ELAPSED_S=3; SWEEP_ARM_RC=0,0; CASES=11; BITWISE_PASS=3; BITWISE_FAIL=8.
STRICT_GATE: all nine launched cases must be bitwise equal to the same-input flag-off control; the gate failed.
PASS: d32, d96, rows32. d32 and d96 are fallback controls, and rows32 is the one-K-block case.
FAIL_MAX_ABS: d64=0.2998046875; d128=0.425537109375; rows64=0.4033203125; rows128=0.408203125; rows512=0.38623046875; rows978=0.367431640625; heads_single=0.34619140625; heads_grouped=0.41064453125.
IDENTITY_NOT_RUN; WALL_NOT_RUN; FIXED_WHEEL_ROW_PROFILE_NOT_RUN; BASELINE_GATE_NOT_RUN because the strict sweep failed first.
COMPARATOR_RC=0 is not a strict pass. The strict failed=1 is recorded in session.env from the eight bitwise_equal=false results.
BASELINE_REFERENCE_NOT_MEASURED: Cloudy's accepted flag-off set is 152.378 / 154.119 / 154.631 / 155.810 / 156.367 / 157.832 ms, median 155.2205 ms, scatter 5.454 ms; shipping wheel reference is 151.137750 ms. No fixed-wheel flag-off wall median was measured in this stopped round.
PRIMARY_EVIDENCE: sweep/analysis.json, sweep/flag0.log, sweep/flag1.log, sweep/session.env, build.env, candidate-build.log, session.env.
CLOUDY_NOTIFIED: fleet say at 2026-12-20T23:35Z with the failed cases and max_abs values.
CLOUDY_RULING: SITE_FALSIFIED and clean NO_OP; the eight max_abs values are byte-identical to R124. R129 evidence was banked at d31db132fbe9733a4f3862f8ec73f0e7518c20ac; the product lines were reverted at 968725889c1950fa714056eab086f631db2bde35. R131 replaces the remaining plain __syncthreads() crossing with __threadfence() plus rocwmma::synchronize_workgroup().
