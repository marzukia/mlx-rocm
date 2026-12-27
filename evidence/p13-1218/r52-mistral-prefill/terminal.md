# R52 mistral prefill reading rerun — corrected

- Job form: PREFILL_ONLY_MAX_TOKENS_0; ten reps; rc=0; complete=true; counter_layout_valid=true. `stream_stable=true` is VACUOUS: `max_tokens=0`, and `stream_sha=e3b0c44298fc1c14` is the SHA-256 of the empty string. Relabel: `NO_OUTPUT_LEG`.
- Validity label: VALID_WITH_CHURN_STATE_LABEL_WALL_FAIL. Churn remains explicit: every rep has 219 evictions.
- Wall gate FAIL: prompt_tokens=1079, median_ms=329.7968441620469, rate_tok_s=3271.7111127656194, percent_of_pin=77.93685206330832, 80-percent line_ms=321.29159818004246, shortfall_ms=8.505245982004453.
- Margin test does not carry the fail: sd_ms=18.038572104503054, median_sem_approx_ms=7.534110282314107, three_sem_ms=22.602330846942323, exceeding the 8.505245982004453 ms shortfall.
- The 19-rep bank has median_ms=328.681010985747, mean_ms=336.88983941254645, and 17/19 reps slower than the line. The FAIL stands on that bank. The current median differs by 0.3394881782045944% in a different job form; no direct speed ratio is claimed.
- Wheel MD5 7f741814096164ab1883328c11882965; weight file bytes 4077480215; active loaded bytes 4077395976.
- Scope: file-only correction; no engine change, board, PR, or merge. Scopes 0.
