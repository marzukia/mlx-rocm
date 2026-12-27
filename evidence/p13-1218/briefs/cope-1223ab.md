VERDICT: BROKEN
The NOT MET direction is supported, but several load-bearing rulings are contradicted by the bank or by Cloudy's own pre-registered reads.

Audit basis: read-only inspection of marzukia/mlx-rocm candidate/r242-repeat-control at 9e1fd42a47515c94839c3be4715b56f36cd0e24f, verified on GitHub and the fleet mirror. Cloudy's brief names ancestor eb9466d9adbeab3d0bdb28afeb352c9c31082715; the R255b raw files are identical at both tips. No GPU run, build, model load, anchor change, vLLM touch, or PR was made. This card is a content commit on candidate/r242-repeat-control.

Denominator: the excluded frozen Phi-4-mini anchor supplies 978 tokens at 9,609.1 tok/s. Parity wall = 978 / 9609.1 * 1000 = 101.778522 ms. Percent = (978 / wall_seconds) / 9609.1 * 100. The 80 per cent line is 127.2232 ms.

## Per assertion

### 1 - S1 execution and medians: YES
- Source: r255b-attempt1/S1-1.json through S1-4.json, raw walls_ms and identity fields.
- Finding: all four arms have rc=0, identity MATCH and nine steady walls. Medians are 127.700136, 127.859528, 127.530325 and 127.733261 ms. Their span is 0.329203 ms, matching the quoted 0.3292 ms.

### 2 - Grade and pooled SE: ARITHMETIC MOSTLY YES; STATISTICAL RULER NO
- Source: the four S1 raw wall arrays and the frozen denominator above.
- Finding: median of the four arm medians = 127.716698567 ms. Rate = 7,657.573 tok/s, which rounds to 7,657.6 rather than 7,657.5. Percent = 79.690850. Margin above 127.2232 ms = 0.493498567 ms.
- Finding: the 36 pooled walls have mean 127.364668 ms, sample SD 3.868833 ms and SE 0.644805 ms. The margin is 0.765345 of that SE, so Cloudy's 0.77 arithmetic reproduces. That SE is not the right ruler for a per-arm-median grade: it measures scatter of individual walls around a grand mean and mixes within-process position variation with between-process variation.
- Finding: as a sensitivity check, the across-process SEM of the mean of the four arm medians is 0.067829 ms from n=4, and every individual arm median is above the line. The smallest arm margin is 0.307125 ms. These are small-n sensitivity estimates, not a new gate, but they show that the pooled SE is not necessary to describe the result.
- Finding: Cloudy's UNRESOLVED label follows only after adopting her pooled-SE three-SE rule. That rule is not an operator ruling. Under the operator's absolute 80 per cent bar, the operator-facing grade is plain FAIL. UNRESOLVED may remain a separate measurement-quality caveat, but it must not become a free pass.

### 3 - S2 protocol fork: PARTLY, WITH AN ARITHMETIC ERROR
- Source: S2.json raw walls_ms and the S1 median-of-medians above.
- Finding: S2 median = 130.180082 ms, rate = 7,512.670 tok/s and percent = 78.182869, not 78.26. The first steady wall is 121.794319 ms; the median of the remaining 26 walls is 130.401842 ms, so the step is 8.607523 ms. The quoted step reproduces.
- Finding: S1 and S2 differ by 2.463383 ms and by 1.507981 percentage points, not 1.43 points. Publishing both figures without averaging is the right handling. It does make the protocol question measured rather than abstract, but the comparison still confounds repetition count with process count because S1 has four processes and S2 has one.

### 4 - Residency discriminator: COUNTER PATTERN YES; BYTE-CAP CONCLUSION UNPROVEN
- Source: S3-1 through S3-4 r255_repetitions and qmm.hip lines 882-899 and 4425-4427.
- Finding: each S3 arm has one cold record with hits=0 and all nine steady records with hits=125. resident_entries=125, cap=3,107,979,264 and effective_cap=6,272,581,632 are unchanged, with zero evictions. The NULL counter gate therefore has a real counter pattern.
- Finding: qmm.hip:882-899 does parse MLX_ROCM_QMM_DEQUANT_CACHE_SIZE and returns zero for the string 0. That proves a parser exists, not that the running process applied zero before cache initialization.
- Finding: qmm.hip:4425-4427 gates the cache path on cache_cap > 0 && cache_max_bytes > 0. If the running capacity really was zero, the source does not support a byte-cap-only explanation; it supports a disabled cache path or an initialization/provenance problem. The byte-cap conclusion is therefore too strong.
- Finding: the zero-card artifact that settles this is a runtime probe printing dequant_cache_capacity() and dequant_cache_max_bytes() after environment initialization, with the wheel MD5 and call order. The existing counters alone cannot distinguish those possibilities.

### 5 - S4 identity and REFUTED: IDENTITY YES; REFUTED NO
- Source: S4-1.json and analysis.json read_evaluation.reads.c and reads.g, plus briefs/r255.md read (c) and read (g).
- Finding: S4-1 has identity OUTPUT_MOVE, status GATE_FAIL, complete=false and stored median NOT_RUN. Its raw nine walls have median 137.308416 ms, but that is an invalid-arm observation, not a valid speed grade. Wheel ebeaf5f4 and head 8bac277c are correctly recorded.
- Finding: read (g) excludes an arm whose identity gate is not MATCH from its arm's read. The analyzer records read (c) as VOID_AS_EXECUTED. Therefore REFUTED is not the valid outcome under the brief's own rules. The correct label is INVALID_ARM / READ_C_NOT_EVALUATED. The arm can refute that particular predicted valid result, but it cannot refute the general scratch-path prediction or close the lever class.

### 6 - Per-arm exclusion: ANALYSIS EXCLUSION YES; EXECUTION RULE UNPROVEN
- Source: briefs/r255.md stop-at-any-failed-gate wording and read (g), r255b session.log lines 354-390, and the NOT_RUN arm records.
- Finding: per-arm exclusion is sound at the analysis level because read (g) already excludes invalid arms while allowing valid arms to stand. It is not proven as an execution rule on one shared card and session. The original brief said stop at any failed gate, and S4-1's different-wheel GATE_FAIL stopped S4-2, S5-ON, S5-OFF and S6-TAIL before they ran.
- Finding: the deciding artifact is a post-S4 clean-session S5 ON/OFF pair and S6-TAIL reference result with per-arm shared-state traces. R255b contains no such artifact because all four arms are NOT_RUN. Until that artifact exists, per-arm exclusion is a design choice, not a demonstrated safety property.

### 7 - Ledger: YES
- Source: analysis.json session, launch_schedule and phase records.
- Finding: ten phase processes executed: S1-1 through S1-4, S2, S3-1 through S3-4 and S4-1. Four planned arms did not run: S4-2, S5-ON, S5-OFF and S6-TAIL. The planned process_count=14 is not the executed count.
- Finding: wall elapsed = 648.868934 s and launcher sleep = 540.001672 s. Wall minus launcher sleep = 108.867262 s, matching the active-card figure 108.867 s. The ledger line is correct.

## Copes found
- Wrong statistical ruler and a noise qualifier that softens the operator's gate.
- S2 percentage error and the resulting protocol-point error; S1 rate rounding error.
- Mechanism story told as measurement in the byte-cap conclusion.
- Label that clears a failure: REFUTED is applied to an arm that its own identity gate excludes.
- Post-hoc execution-rule change without a shared-state witness.
- Stale audit target: the brief names eb9466d9 while the current tip is 9e1fd42a.

## Refuted by example
- qmm.hip:4425-4427 refutes a byte-cap-only explanation when the entry capacity is actually zero.
- S4-1's OUTPUT_MOVE and the analyzer's VOID_AS_EXECUTED read (c) refute the REFUTED label under the pre-registered rules.
- All four S1 arm medians above 127.2232 ms refute treating the result as a free pass merely because the pooled SE is large.

## The gap
- No runtime witness for the effective entry capacity and byte cap at cache initialization.
- No valid S4 arm or S4-2 result.
- No executed S5 environment pair or S6-TAIL reference licence.
- No clean-session shared-state control after the different-wheel identity failure.
- No operator-approved three-SE rule; the current rule is Cloudy's.

## Cheapest next test
- Run a zero-card runtime probe that prints dequant_cache_capacity() and dequant_cache_max_bytes() after environment initialization, together with wheel MD5 and call order. If capacity is zero and steady hits remain 125, initialization order or wheel provenance is wrong. If capacity is zero and steady hits are zero, the entry-count knob works and the byte-cap-only story is refuted. If capacity is positive despite the environment value zero, the parser or initialization path is wrong.

## Check lines
- R255 bank MD5: 96 OK, 0 FAILED across 104 files. Bank line-wrap rc=0 and identifier scan returned zero hits.
- Card line-wrap and identifier scans return zero hits.
- No builds, runs, GPU probes, anchor changes or vLLM changes. Worktree is clean after the content commit.
