STATUS: R131_STEP2_SWEEP_FAIL; SITE_FALSIFIED; ROUND_4_CLOSED; STEP3_NOT_RUN; STEP4_NOT_RUN.
SOURCE_HEAD=176f37480ddf59fc6a8a5a957d3dd7f70ed14beb; REVERT_HEAD=8f1b30fd2c0d85b6947aceb8fc4ad1f93f7cb59e; WHEEL_MD5=1a4cffdc90c9574ce6be4c7b20af750e.
BUILD_ELAPSED_S=181; BUILD_RC=0; SWEEP_ELAPSED_S=2; SWEEP_ARM_RC=0,0; CASES=11; BITWISE_PASS=3; BITWISE_FAIL=8.
FAIL_MAX_ABS: d64=0.2998046875; d128=0.425537109375; rows64=0.4033203125; rows128=0.408203125; rows512=0.38623046875; rows978=0.367431640625; heads_single=0.34619140625; heads_grouped=0.41064453125.
FINGERPRINT_DIFF: all 11 cases have identical max_abs, entries_above_1e-3, head_dim_index, and row_index across R124, R129, and R131. The R129 and R131 changes are NO_OUTPUT_CHANGE on this battery.
IDENTITY_NOT_RUN; WALL_NOT_RUN; FIXED_WHEEL_ROW_PROFILE_NOT_RUN; BASELINE_GATE_NOT_RUN because the strict sweep failed first.
COMPARATOR_RC=0 is preserved in sweep/session.env; the strict chained session records failed=1 and rc=1.
CLOUDY_RULING: SWEEP_FAIL, site FALSIFIED, round 4 closed. The R131 revert is committed at 8f1b30fd2c0d85b6947aceb8fc4ad1f93f7cb59e.
PRIMARY_EVIDENCE: sweep/analysis.json, fingerprint-diff.json, fingerprint-diff.log, build.env, candidate-build.log, session.env.
