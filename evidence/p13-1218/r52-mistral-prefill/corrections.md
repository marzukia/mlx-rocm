# Mistral wall and output-leg corrections

- Cloudy's 01:00Z file-only corrections are applied to the derived R52 records. Raw run JSON is unchanged.
- `stream_stable=true` is VACUOUS because `max_tokens=0`; `stream_sha=e3b0c44298fc1c14` is the SHA-256 of the empty string. Relabel: `NO_OUTPUT_LEG`.
- Current run: prompt_tokens=1079, median_ms=329.7968441620469, rate_tok_s=3271.7111127656194, percent_of_pin=77.93685206330832, 80-percent line_ms=321.29159818004246, shortfall_ms=8.505245982004453. Verdict: FAIL versus the 80-percent bar.
- Margin test: sd_ms=18.038572104503054, median_sem_approx_ms=7.534110282314107, three_sem_ms=22.602330846942323. The 3-sem value exceeds the 8.505245982004453 ms shortfall, so this run's own margin test does not carry the fail.
- The 19-rep bank at evidence/p13-1218/mistral-a1/mistral-7b.json has median_ms=328.681010985747, mean_ms=336.88983941254645, and 17/19 reps slower than the line. The FAIL stands on that bank. The current median differs by 0.3394881782045944% in a different job form.
- Scope: file-only correction; no engine change, board, PR, or merge. Scopes 0.
