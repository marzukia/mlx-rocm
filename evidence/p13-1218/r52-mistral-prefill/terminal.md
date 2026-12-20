# R52 mistral prefill reading rerun

- Job form: PREFILL_ONLY_MAX_TOKENS_0; ten reps; rc=0; complete=true; stream_stable=true; counter_layout_valid=true.
- Validity label: VALID_WITH_CHURN_STATE_LABEL. The run is not a zero-eviction board pass: churned=true and every rep has 219 evictions. RB_CHURN_STATE_LABEL=1 is explicit.
- Wheel MD5 7f741814096164ab1883328c11882965; prompt tokens 1079; weight file bytes 4077480215; active loaded bytes 4077395976.
- Steady n=9 median_ms=329.7968441620469 spread_ms=57.844809954985976; cold wall_ms=2954.4747311156243; stream_sha=e3b0c44298fc1c14.
- lpxb3 comparison: prior DIFFERENT_STATE rc=2 with four steady reps and median 309.94775402359664 ms; this run is rc=0 with nine steady reps. The job forms differ (max_tokens=0 versus identity_run(...,1)), so no direct speed ratio is claimed.
- Scope: no engine change, board, PR, or merge. Scopes 0.
