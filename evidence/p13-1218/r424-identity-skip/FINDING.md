# R424 identity-skip with realized skip counts

- Terminal: the ordered primary estimators PASS. Median-of-pairs mean saving is 2.1754874712011465 ms at pair SEM 0.06964882231076014 ms with 12/12 positive pairs. The 2-and-2 trimmed mean is 2.2469040923169814 ms at pair SEM 0.05125054927179253 ms with 12/12 positive pairs. Both are above the 2.0 ms bar and below the 0.5 ms SEM stop threshold.
- Context retained without hiding the outliers: the retained-mean saving is 3.295223477956218 ms at pair SEM 2.0576950202592688 ms with 11/12 positive pairs. The retained-mean SEM exceeds the stop threshold; no additional pairs were run to chase resolution.
- Source and build: head 88bccd9fb5fd575242236bd992eeb91e15114faf, library MD5 bcef4da3ccaaac8b82aa09d71307c2d0. Attempt 3 built in 178 seconds with config, symbol, and import gates PASS.
- Execution: all 24 timed runs in attempt 3 exited 0. Attempts 1 and 2 are preserved separately; attempt 1 lacked an OFF-arm summary and attempt 2 hit the 120-second first-arm timeout. No graded arm was retried to improve a number.
- Realized skips: ON skipped 19,628,424 of 27,708,096 chunk-executions, fraction 0.7084003173657258. OFF skipped 0. The corrected opportunity fraction is 0.820871; the realized fraction is 0.8629861663595447 of that opportunity.
- Output and layout: 12/12 paired output comparisons and 2/2 shipped-control comparisons PASS. All 24 raw output-gate records match the shipped logits and stream digests. Maximum dynamic_smem is 19,712 B. All 24 arms have the expected flag print.
- Tail: ON 1/240 versus OFF 2/240 at each arm's own median plus 20 ms; exact two-sided Fisher p=1.0. The tail is not attributable.
- Cost ratios: median-of-pairs is 0.5895629007126173 of the R420 full-class mean and 0.5127702972784154 of its median. Trimmed mean is 0.6089169953059078 and 0.5296034542259788 respectively. These are measurements, not a new anchor percentage.
- Evidence: ANALYSIS.json contains pair-level values, all arm distributions, skip counts, gate checks, tail counts, and build provenance. RAW-FILE-LIST.json and scrub-manifest.json preserve the raw-file regime.
