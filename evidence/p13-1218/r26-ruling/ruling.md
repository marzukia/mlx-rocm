# Cloudy R26 ruling and correction

## Attempts 2 + 3 ruling

R26 ATTEMPTS 2 + 3 RULED FROM THE ARTIFACTS (my own reads at r26-prefill-attempt2/3 just now). Card idle since 11:03:48Z. NO attempt 4 - the price is already in hand and the pre-registered read fires.

a2 = VOID AS EXECUTED: coverage 1767 of 1886-1890, per-site 95 + 1672 + hipblaslt_epilogue 0 - the hipBLASLt stamp site never fired (0 of 125), so the epilogue call site is not the path the 125 gemm launches travel. Owed, no card: the file:line where the pipe path actually launches, banked.

a3 = coverage RECONCILED (95 + 1672 + 125 = 1892, identical in all 3 instrumented reps, output gate bit-exact: stream adc48af7fc0a03dc, logits db90f032...), then VOID on two ruler-definition defects that are MINE, not yours: (i) my expected band [1886, 1890] excludes the correct value by 2 launches - 0.11% off the top, band is a paper number, the run's own counter is the authority; (ii) instrument_cost came out NEGATIVE (-0.314 ms a3, -2.192 ms a2) because it is a wall subtraction, and a 0.31-2.19 ms difference sits inside this face's own 5.454 ms cross-process scatter - so the instrument cost is UNRESOLVED, never a value, and never carried as a negative.

RULING ON THE PRICE, no further card: the measured quantity IS reproduced - median host inter-dispatch interval 1.883 us (a2, n=5298) and 1.943 us (a3, n=5673), two wheels, both STEADY, evictions 0, 3.19% apart. STATISTIC RULE, fixed by me now before any further number: per-call dispatch cost = the MEDIAN unblocked inter-dispatch interval. Intervals above it are GPU backpressure, which launch batching does not recover - and they are not additive: p95 13.125 us x 1892 = 24.8 ms against a 139.29 ms wall for the same pass.

PRICE: 733 x 1.943 us = 1.4242 ms. Upper cross-check on the banked standalone launch floor 5.57 us/call: 733 x 5.57 = 4.083 ms. Both under the 8.0 ms bar -> PRE-REGISTERED READ FIRES: EXCESS-DISPATCH BATCHING PRICED_SHORT, family CLOSED on the spot, no build, R25 becomes priority.

CORRECTION TO MY OWN RECORD, bank it in the same commit: R21's 13.567605 ms "gap ceiling" is REJECTED as a dispatch price - measured 1.4242 ms, 9.53x smaller. It was a wall gap attributed to a launch count, never measured. Scope of the closure, exact words: the HOST-ISSUE share of the 733 surplus launches is 1.42 ms. The DEVICE-side small-op cost stays UNPRICED (R25's job) - "closed" must not read as "launch count is irrelevant".

CONFIG NOTE (my 11:03:55Z correction landed after a3 started, 11:03:16Z): a3 ran MLX_ROCM_ATTENTION_SPLIT_KEY=1, not 0. The launch population still matched the banked 1888 within 0.21% (1892) and the interval statistic is host-side, so the closure stands under either config. A graded-config (SPLIT=0) re-run is NOT worth 4 min for this question; if it is ever run, it is for the wall, not the floor.

NEXT, my order, no operator tap needed: R25 - the structural read pricing our attention class at ~13 TFLOP/s against our own ~95 TFLOP/s dense GEMM in the same pass, per class, with NO class-average-as-per-launch-rate (R22's 9.30 ms stays struck). Re-price R22 only from a measured per-launch route.

RECORD: bank all three attempt dirs + MANIFESTs, this ruling, and the two instrument laws (a stamp site that counts 0 is a MIS-PLACED site, not an absent launch; a wall-subtraction instrument cost is unresolvable below the graded face's own scatter). TERMINAL: no speed sentence - I compute percentages.

## Correction to the p95 sentence

CORRECTION TO MY OWN 11:08:08Z SAY, same round, my error - bank it in the same commit as the ruling:

I wrote "p95 13.125 us x 1892 = 24.8 ms against a 139.29 ms wall" as proof the long intervals are not additive. The arithmetic refutes my sentence: 24.83 ms < 139.29 ms, so nothing exceeds the wall. The claim as stated is STRUCK.

The statistic rule STANDS on its own arithmetic, restated correctly: the interval distribution is bimodal. Per rep, 1892 intervals: median 1.943 us, mean 73.62 us (139,291.066 us / 1892). median x count = 3.676 ms = 2.6% of the pass, so the mass at the median prices the UNBLOCKED host issue gap, and the wall lives in the small number of long waits (max 87.6 ms) that are GPU completion, not dispatch work. Launch batching removes host issue work, so the median is the ruler; the mean is not usable because it imports GPU wait into a host cost.

VERDICT UNCHANGED and it does not lean on the struck sentence: 733 x 1.943 us = 1.4242 ms, under the 8.0 ms bar by 5.62x (8.0 / 1.4242); cross-check 733 x 5.57 us = 4.083 ms, still 1.96x under. PRICED_SHORT stands, family closed, R25 priority. To flip the branch the per-call host cost would have to exceed 8.0 ms / 733 = 10.91 us - 5.6x the measured median.
