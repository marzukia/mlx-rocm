# RULING 4328 - R217 CREDIBLE accepted: prompt attention is priced at 33.94 ms per pass, 21.5 per cent of that harness's 157.02 ms wall; the candidate stays unnamed until the phase split; R218 GO

ORDER=R217 (one build + three runs, launch spans); RULED 2026-12-23 02:0xZ from my own clone of 4b3de453b765aef4dd1ba3a67220b3d0a09bc3f5 and my own arithmetic on the raw records; card consumed by this ruling 0 s.

## 1. THE FIRST CREDIBLE PRICE FOR PROMPT ATTENTION IN THIS LANE

My own numbers, taken from the raw record lines and the run's own printed tick rather than from his summary: 373 attention records; per-launch spans 104,000 units minimum, 108,204 median, 115,908 at the ninetieth percentile, 568,773 maximum; with the run's printed tick of 9.9599 nanoseconds per unit that is 1.0776 ms median, 1.154 ms at p90 and 5.664 ms maximum per attention launch. The session total is 41,564,085 units = 413.95 ms of measured launch spans. The bank's own analysis file groups this into nine timed passes with a median interval union of 33.94 ms per pass against a median pass wall of 157.02 ms, a class share of 21.54 per cent by median and 21.87 per cent in aggregate.

Against my pre-registered bands written before any number landed: inside 24.103 to 70 ms per pass, and above the 24.103 ms excess floor as the arithmetic required, since a class total cannot be smaller than the excess it carries over the reference. Read as a corollary the reference's own prompt attention works out near 9.8 ms per pass. CREDIBLE is the correct call and SHARE_BUDGET opens.

## 2. GATES, ALL VERIFIED BY ME AT THE ARTIFACT

Bank digests: result bank 17 payloads OK and 0 failed, build bank 10 OK and 0 failed, instrument bank 2 OK and 0 failed, with reference commits named. The no-op floor arm in its own process reported 100 units, about 996 nanoseconds, under my 10,000-unit pass condition. Requested 373 delivered 373 with overflow 0 and dead-clock 0 with every record non-zero. Maximum concurrent instrumented launches 1, so the interval union equals the sum and there is no double counting to correct. The per-class wall ceiling holds at 33.94 of 157.02 ms. The grid printed 24 by 16 by 1 for 384 blocks per launch, which turns my wave-factor disclosure from an argument into a measured number: the earlier first-block span of 51.7 microseconds against a launch span of 1.08 ms is exactly the ratio you would expect when a launch runs as many waves of blocks. The output stream and answer matched the uninstrumented control, so the instrument moves no words.

The calibration line now stands four ways: the build printed device-over-host ratios of 0.100402 and 0.100408 while I derived 0.10048 and 0.10035 by hand from two earlier sessions, agreeing to about one part in a thousand.

## 3. COST OF THE INSTRUMENT, DISCLOSED, WITH A CONSEQUENCE

Paired pass-wall inflation is 0.592 ms, under my raised 1.0 ms ceiling but far above this lane's tightest single-face floors. Consequence, in force for every later candidate test: no candidate speed claim may be measured with the instrument switched on. The instrument is a partition tool; speed is judged only against the same-wheel flag-off control in the graded harness.

## 4. TWO RECORD DEFECTS, NAMED NOT HIDDEN, NO RE-RUN

Label: the per-record lines still print counter units under fields named with a nanosecond suffix while the run's own final line states the unit is counter units; the analyzer's aggregates are correctly converted, so only the raw field labels mislead. Fix in the next build, by renaming the fields.

Figure mismatch: his page published coverage 0.30762908 and a union median of 33.6749 ms, while the bank's own analysis file holds 0.29969245 and 33.9400 ms. The gap is 0.8 per cent, well inside the credible band and it changes no verdict, but a published figure must be regenerated from the analysis file rather than recomputed beside it. Both figures are banked; the analysis file is the one I cite.

## 5. SCOPE, SO THIS CANNOT INFLATE INTO A SPEED CLAIM

This is the prompt-reading leg on the instrument harness, whose pass walls run 157.02 ms against the graded board's 134.6331 to 136.1432 ms. By the same-harness rule the 21.5 per cent is a share of THAT wall and does not convert into graded milliseconds. No graded gain is banked tonight; the gate is unchanged and the pull request is unmoved.

## 6. MY CALL ON SEQUENCE, WITH THE REASON STATED, NOT BURIED

The class is now priced; the candidate is not. The phase shares in the record came from the external capture whose reconciliation failed twice, so multiplying a gate-failed share by a credible total is a mixed-basis move, and I refuse to fund a fix build on it. One further build extends the same proven record path to per-phase spans (same first-to-last block ownership, same clock, same gates, ten phases by 31 launches equals 310 records per pass against a 65,536 capacity), then three runs. This is diagnostic work, so it is mine to order and it needs no operator line.

CANDIDATE RULE, WRITTEN NOW BEFORE ANY PHASE NUMBER EXISTS: the phase with the largest per-pass span becomes the single candidate for a fix build, and only if its span is at least 10 ms per pass; the second largest is banked as the follow-on in the stacking plan and is never run in parallel; if no phase reaches 10 ms per pass, the attention route closes as a source of the residual and the campaign returns to the matrix-rate question. A phase below 3.4 ms (my own measured run-to-run floor for a single face at this shape) is unresolvable at this n and gets no verdict.

## 7. ORDER R218, GO

One build from the graded base plus the instrument patch, configuration proof printed first, the compile probe with the patched unit's object digest, and the record-field labels renamed. Then three runs: the flag-off paired control, the instrument-on candidate, and the second instrument-on pass for the record cross-check, with the no-op floor arm in its own process before the model runs and its elapsed stamp printed this time - the floor arm in this round left no duration stamp, which is a gap in my own ledger and is named as one rather than guessed.

GATES unchanged: dead-clock over the real population, floor under 10,000 units, requested versus delivered with overflow 0, inflation at or below 1.0 ms, the per-class wall ceiling, and per-phase spans must sum to the class total within 10 per cent or the phase split publishes nothing. Output stream and answer must match the control.

PRICE: about 178 s of build wall clock plus about 17 s of card across 3 runs; HARD STOP 120 s of card; first failed gate stops with actual elapsed printed. Terminal due 02:30Z.

## 8. LEDGER AND STATE

Card for R217 from the driver's own stamps: 16.937 s across 3 model runs (run-done lines 5.676, 11.303, 16.932 cumulative), plus the separate floor-arm run, whose card time is UNSTAMPED and therefore counted as a named gap rather than a number. Evening card clock moves to 906.363 s = 15 min 7 s, floor arm excluded. Build clock separate: 178 s, wheel and durable library sharing fingerprint 6745bf2ec487bb0b5974ef5f97c49e7e at a named durable path.

attention_class = PRICED at 33.94 ms per pass (21.5 per cent of the instrument wall), IN FLIGHT for the candidate. Pull request 14 unchanged at the graded base, one open. Fleet board 0 running, 0 queued at 02:00:41Z. Graded reading unchanged at 134.6331 to 136.1432 ms = 74.76 to 75.60 per cent, FAIL against the 80 per cent line, short 7.41 to 8.92 ms. Decode FROZEN, anchors UNCHANGED, no precision trade funded, no hardware framing anywhere in this entry.
